// Cold-tier V codecs (AC922 tier-TQ, docs/ac922-tier-tq-landing.md): a pool row's q8_0 bytes and
// a host arena row's TurboQuant bytes, converted in place of the copied bytes a tier's blocks
// move with (see `src/model/core/tier_tq.rs` for the CPU references these must match bit for
// bit, and `src/cuda/turboquant.cu` for the cache format: the same `sign`, transform, tables and
// bit planes, so a head encoded here reads back through the same quantize the cache writes use).
//
//   egress: q8_0 rows -> TurboQuant rows (a tier's eviction, executed on the GPU while the
//           rows are still in the pool; writes every byte of the cell, padding zeroed, so a
//           content-addressed conv-tier blob keys a fixed byte string).
//   ingest: TurboQuant rows -> q8_0 rows (a staged read, and a conv-tier hydrate upload):
//           the attention kernels keep reading q8_0 rows in the original basis, untouched.

#include <cuda_fp16.h>
#include <cstdint>

extern "C" {

// turboquant::Tables (shared header shape, see src/model/core/turboquant.rs).
struct TqTables {
    float g3[8], t3[7];
    float g4[16], t4[15];
};

// tier_tq::KernelCodec.
struct TierTq {
    const char * q8;          // q8_0 rows (a pool tensor's block rows, or a staging slot's)
    char * tq;                // TurboQuant rows (the host arena's)
    int64_t q8_stride;        // bytes of one row of d * n_kv values as q8_0
    int64_t tq_stride;        // bytes of one row as a cell (turboquant::cell_bytes)
    int32_t d, n_kv, bits;
    uint32_t seed;
    float rsd;                // 1 / sqrt(d)
};

int legion_tier_tq_egress(const TierTq * p, const TqTables * t, const int32_t * rows, int64_t n, void * stream);
int legion_tier_tq_ingest(const TierTq * p, const TqTables * t, const int32_t * rows, int64_t n, void * stream);

}  // extern "C"

namespace {

constexpr int MAX_D = 512;  // largest head (turboquant::head_ok)

// ggml's block_q8_0: 32 values, an F16 scale ahead of the bytes.
struct Q8Block {
    half d;
    signed char q[32];
};

// turboquant::sign.
__device__ __forceinline__ float tq_sign(uint32_t seed, uint32_t j) {
    uint32_t h = seed * 0x9E3779B1u ^ j * 0x85EBCA77u ^ 0x5bd1e995u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return (h & 1) ? -1.0f : 1.0f;
}

// turboquant::fwht in the CTA's order (shared memory; the same butterflies as the cache kernels).
__device__ void fwht_smem(float * x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        __syncthreads();
        for (int t = threadIdx.x; t < n / 2; t += blockDim.x) {
            const int i = (t / h) * 2 * h + t % h;
            const float a = x[i], b = x[i + h];
            x[i]     = __fadd_rn(a, b);
            x[i + h] = __fsub_rn(a, b);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ const float * centroids(const TqTables & t, int bits) {
    return bits == 3 ? t.g3 : t.g4;
}

// The index of value i (lane bit `sh` of its group of 32) from a group's bit planes.
__device__ __forceinline__ int index_of(const uint32_t * w, int bits, int sh) {
    int idx = 0;
#pragma unroll
    for (int p = 0; p < 4; p++) {
        if (p < bits) {
            idx |= ((w[p] >> sh) & 1) << p;
        }
    }
    return idx;
}

// Grid (n, n_kv), 128 threads: row `rows ? rows[i] : i`'s head as TurboQuant, the cell's every
// byte written (the pad zeroed: a conv-tier blob's key is a hash of the whole row).
__global__ void __launch_bounds__(128) tier_egress(const TierTq p, const TqTables tb, const int32_t * rows) {
    __shared__ float v[MAX_D];
    __shared__ float part[32];
    __shared__ float s_inv;
    const int h = blockIdx.y;
    const int64_t r = rows ? rows[blockIdx.x] : blockIdx.x;
    const int d = p.d;
    const int64_t cell = d * p.bits / 8;              // the head's index bytes
    const int64_t hq = (int64_t) h * d / 32;          // the head's first q8_0 block
    const Q8Block * src = (const Q8Block *) (p.q8 + r * p.q8_stride) + hq;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        const Q8Block & b = src[j >> 5];
        v[j] = __fmul_rn((float) b.q[j & 31], __half2float(b.d));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        v[j] = __fmul_rn(tq_sign(p.seed, j), v[j]);
    }
    __syncthreads();
    if (threadIdx.x < 32) {  // turboquant::norm: lane l of values l, l + 32, ..., summed in order
        float s = 0.0f;
        for (int j = threadIdx.x; j < d; j += 32) {
            s = __fadd_rn(s, __fmul_rn(v[j], v[j]));
        }
        part[threadIdx.x] = s;
    }
    __syncthreads();
    char * out = p.tq + r * p.tq_stride;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int l = 0; l < 32; l++) {
            s = __fadd_rn(s, part[l]);
        }
        const float n = __fsqrt_rn(s);
        s_inv = n > 0.0f ? __fdiv_rn(1.0f, n) : 0.0f;
        *(half *) (out + (int64_t) p.n_kv * cell + 2 * h) = __float2half_rn(n);
    }
    fwht_smem(v, d);
    const float * bounds = p.bits == 3 ? tb.t3 : tb.t4;
    const int nb = (1 << p.bits) - 1;
    uint32_t * words = (uint32_t *) (out + (int64_t) h * cell);
    for (int j = threadIdx.x; j < d; j += blockDim.x) {  // turboquant::encode_head's planes
        const float z = __fmul_rn(v[j], s_inv);
        int idx = 0;
        for (int k = 0; k < nb; k++) {
            idx += z > bounds[k];
        }
        for (int pp = 0; pp < p.bits; pp++) {
            const uint32_t w = __ballot_sync(0xffffffffu, (idx >> pp) & 1);
            if (j % 32 == 0) {
                words[(j / 32) * p.bits + pp] = w;
            }
        }
    }
    // The cell's pad (the row's bytes past the last head's norm): zeroed by the first threads of
    // the last CTA per row - cheap, and a whole row's bytes only settle once every head is done.
    if (p.tq_stride > (int64_t) p.n_kv * (cell + 2) && threadIdx.x == 0 && blockIdx.y == p.n_kv - 1) {
        __threadfence_block();  // the CTA's own writes precede the fence
        for (int64_t b = (int64_t) p.n_kv * (cell + 2); b < p.tq_stride; b++) {
            out[b] = 0;
        }
    }
}

// Grid (n, n_kv), 128 threads: row `rows ? rows[i] : i`'s head, a q8_0 row in the original
// basis: the decode of `tq_rows`, quantized the way ggml writes a q8_0 cache row
// (an F16 amax / 127 scale, round-half-away quants; see tier_tq::ingress_ref).
__global__ void __launch_bounds__(128) tier_ingest(const TierTq p, const TqTables tb, const int32_t * rows) {
    __shared__ float v[MAX_D];
    __shared__ float g[16];
    if (threadIdx.x < 16) {
        g[threadIdx.x] = threadIdx.x < (1 << p.bits) ? centroids(tb, p.bits)[threadIdx.x] : 0.0f;
    }
    __syncthreads();
    const int h = blockIdx.y;
    const int64_t r = rows ? rows[blockIdx.x] : blockIdx.x;
    const int d = p.d;
    const int64_t cell = d * p.bits / 8;
    const char * src = p.tq + r * p.tq_stride;
    const float s = __fmul_rn(__half2float(*(const half *) (src + (int64_t) p.n_kv * cell + 2 * h)), p.rsd);
    const uint32_t * w = (const uint32_t *) (src + (int64_t) h * cell);
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        v[j] = __fmul_rn(s, g[index_of(w + (j / 32) * p.bits, p.bits, j % 32)]);
    }
    __syncthreads();
    fwht_smem(v, d);
    for (int j = threadIdx.x; j < d; j += blockDim.x) {  // unrotate: D H y / sqrt(d)
        v[j] = __fmul_rn(__fmul_rn(tq_sign(p.seed, j), v[j]), p.rsd);
    }
    __syncthreads();
    Q8Block * dst = (Q8Block *) ((char *) p.q8 + r * p.q8_stride) + (int64_t) h * d / 32;
    // One warp per group of 32 values (d a multiple of 32, the block a multiple of 32 threads).
    for (int t = threadIdx.x; t < d; t += blockDim.x) {
        const int lane = t & 31;
        if (lane != 0) {
            continue;  // warp-uniform below; the other lanes' groups come round in stride
        }
        const int grp = t >> 5;
        float amax = 0.0f;
        for (int l = 0; l < 32; l++) {
            amax = fmaxf(amax, fabsf(v[grp * 32 + l]));
        }
        // ggml's quantize (see q8_group::quantize_block): the quants divide by the
        // unrounded `amax / 127`, the F16 round trip is only the stored scale.
        const float d32 = __fdiv_rn(amax, 127.0f);
        Q8Block o;
        o.d = __float2half_rn(d32);
        for (int l = 0; l < 32; l++) {
            o.q[l] = amax != 0.0f ? (signed char) roundf(__fdiv_rn(v[grp * 32 + l], d32)) : 0;
        }
        dst[grp] = o;
    }
}

}  // namespace

extern "C" int legion_tier_tq_egress(const TierTq * p, const TqTables * t, const int32_t * rows, int64_t n,
                                     void * stream) {
    if (p->d > MAX_D || p->d % 32 != 0 || (p->bits != 3 && p->bits != 4)) {
        return 1;
    }
    if (n > 0) {
        tier_egress<<<dim3((unsigned) n, p->n_kv), 128, 0, (cudaStream_t) stream>>>(*p, *t, rows);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

extern "C" int legion_tier_tq_ingest(const TierTq * p, const TqTables * t, const int32_t * rows, int64_t n,
                                     void * stream) {
    if (p->d > MAX_D || p->d % 32 != 0 || (p->bits != 3 && p->bits != 4)) {
        return 1;
    }
    if (n > 0) {
        tier_ingest<<<dim3((unsigned) n, p->n_kv), 128, 0, (cudaStream_t) stream>>>(*p, *t, rows);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
