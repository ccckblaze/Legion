// paged_attn's extern "C" entry points, the prefill kernel choice and the tiered-pool pieces (see
// common.cuh); the kernels of each head size are compiled in d128.cu, d256.cu and d512.cu.
#include "common.cuh"

namespace legion_paged {

int g_prefill = LEGION_PREFILL_AUTO;
thread_local int t_prefill = -1;
thread_local int t_prefill_all = -1;
thread_local int64_t t_m884_launches = 0;
thread_local int64_t t_ffma_launches = 0;
thread_local int64_t t_vsplit_launches = 0;
thread_local int64_t t_wq_launches = 0;
int g_qm = 1;
thread_local int t_qm = -1;
thread_local int64_t t_qm_launches = 0;
thread_local int t_decode_f16 = -1;
thread_local int64_t t_decode_f16_launches = 0;
thread_local int64_t t_oq_launches = 0;
thread_local int64_t t_part_launches = 0;
thread_local int32_t t_part_info[3] = { 0, 0, 0 };

}  // namespace legion_paged

namespace {

// ---------------------------------------------------------------------------------------------
// Pieces of a prefill over a tiered pool (#352). The prefill kernels stream every key block once
// per query tile (64 query columns), which costs nothing extra from VRAM but multiplies a host
// block's link traffic by the tiles of the step (64 for a 512-token step at 8 query heads per kv
// head). A piece instead copies its host blocks into VRAM staging slots once, and every tile then
// reads them there; pieces after the first merge their rows into the first's output through the
// rows' running (max, sum) (merge_row).
// ---------------------------------------------------------------------------------------------

constexpr int BUILD_THREADS = 1024;

// Exclusive prefix sum of x over the CTA (BUILD_THREADS threads) and the total; sw: 32 ints.
__device__ __forceinline__ int2 cta_scan(int x, int * sw) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int v = x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, v, o);
        v += lane >= o ? y : 0;
    }
    if (lane == 31) {
        sw[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        int t = sw[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, t, o);
            t += lane >= o ? y : 0;
        }
        sw[lane] = t;
    }
    __syncthreads();
    const int2 r = make_int2((warp > 0 ? sw[warp - 1] : 0) + v - x, sw[31]);
    __syncthreads();
    return r;
}

// One CTA: the piece's walk entries per sequence (piece_blk / piece_ent / piece_n), the pool
// block of each staging slot (src) and the slots in use (piece_cnt).
// `slot_base` is the first staging slot of the piece's half of the staging ring (the piece
// shadow, legion_paged_attn_pieces): a staged entry is -1 - (slot_base + slot), so the
// attention kernel's Walk reads the piece's own half while the other half fills. 0 serial.
__global__ void __launch_bounds__(BUILD_THREADS) paged_piece_build(const legion_paged_attn p, int hbm, int cap, int piece, int32_t * src, int slot_base) {
    __shared__ int sw[32];
    int32_t * blk = (int32_t *) p.piece_blk;
    int32_t * ent = (int32_t *) p.piece_ent;
    int host = 0;  // host blocks so far, over the sequences in order
    for (int seq = 0; seq < p.n_seqs; seq++) {
        const int64_t row = (int64_t) seq * p.table_width;
        const int n_past = p.n_past[seq];
        const int b0 = first_key(n_past, p.window) / BLK;
        const int b1 = min((n_past + p.n_tok - 1) / BLK, p.table_width - 1);
        int n = 0;
        for (int c = b0; c <= b1; c += BUILD_THREADS) {
            const int b = c + threadIdx.x;
            const bool valid = b <= b1;
            const int e = valid ? p.table[row + b] : 0;
            const bool is_host = valid && e >= hbm;
            const int2 h = cta_scan(is_host, sw);
            const int ord = host + h.x;
            const bool in = valid && (is_host ? ord / cap == piece : piece == 0);
            const int2 k = cta_scan(in, sw);
            if (in) {
                blk[row + n + k.x] = b;
                if (is_host) {
                    const int slot = ord - piece * cap;
                    ent[row + n + k.x] = -1 - (slot_base + slot);
                    src[slot] = e;
                } else {
                    ent[row + n + k.x] = e;
                }
            }
            host += h.y;
            n += k.y;
        }
        if (threadIdx.x == 0) {
            ((int32_t *) p.piece_n)[seq] = n;
        }
    }
    if (threadIdx.x == 0) {
        *(int32_t *) p.piece_cnt = max(0, min(host - piece * cap, cap));
    }
}

constexpr int COPY_PARTS = 8;

// Grid (cap, COPY_PARTS): slot blockIdx.x's block, K and V, from the pool into staging slot
// `slot_base + slot` (the piece's half of the staging ring, slot_base 0 serial); K's only in
// Gemma 4's compact cache (C, #551), whose V lies in K's cells.
template <bool C = false>
__global__ void __launch_bounds__(256) paged_piece_copy(const legion_paged_attn p, const int32_t * src,
                                                         int slot_base) {
    const int slot = slot_base + blockIdx.x;
    if (blockIdx.x >= *p.piece_cnt) {
        return;
    }
    const int64_t e = src[blockIdx.x];
    for (int kv = 0; kv < (C ? 1 : 2); kv++) {
        const int64_t bytes = BLK * (kv == 0 ? p.k_cell : p.v_cell);  // a multiple of 16
        const uint4 * from = (const uint4 *) ((const char *) (kv == 0 ? p.k : p.v) + e * bytes);
        uint4 * to = (uint4 *) ((kv == 0 ? p.k_stage : p.v_stage) + slot * bytes);
        const int64_t n = bytes / 16, per = (n + COPY_PARTS - 1) / COPY_PARTS;
        const int64_t i1 = min(n, (blockIdx.y + 1) * per);
        for (int64_t i = blockIdx.y * per + threadIdx.x; i < i1; i += blockDim.x) {
            to[i] = from[i];
        }
    }
}

}  // namespace

int legion_paged_attn_quant_ok(void) {
    return fa::available() ? 1 : 0;
}

int legion_paged_attn_split_ok(void) {
    return (!fa::available() || use_wmma()) && !use_m884() ? 1 : 0;
}

int legion_paged_attn_wmma_quant_ok(void) {
    return legion_device::compute_capability() >= 70 ? 1 : 0;
}

int64_t legion_paged_attn_wq_launches(void) {
    return t_wq_launches;
}

int64_t legion_paged_attn_m884_launches(void) {
    return t_m884_launches;
}

int64_t legion_paged_attn_ffma_launches(void) {
    return t_ffma_launches;
}

void legion_paged_attn_set_decode_f16(int on) {
    t_decode_f16 = on;
}

int64_t legion_paged_attn_decode_f16_launches(void) {
    return t_decode_f16_launches;
}

int legion_paged_attn_fill_splits(int slots, int units, int room, int blocks) {
    return fill_splits(slots, units, room, blocks);
}

int64_t legion_paged_attn_vsplit_launches(void) {
    return t_vsplit_launches;
}

int64_t legion_paged_attn_qm_launches(void) {
    return t_qm_launches;
}

int64_t legion_paged_attn_oq_launches(void) {
    return t_oq_launches;
}

int64_t legion_paged_attn_part_launches(void) {
    return t_part_launches;
}

void legion_paged_attn_part_info(int32_t * out) {
    for (int i = 0; i < 3; i++) {
        out[i] = t_part_info[i];
    }
}

void legion_paged_attn_set_qm(int on, int this_thread) {
    if (this_thread > 0) {
        legion_paged::t_qm = on;
    } else {
        __atomic_store_n(&legion_paged::g_qm, on, __ATOMIC_RELAXED);
    }
}

void legion_paged_attn_set_prefill(int kernel, int this_thread) {
    if (this_thread == 2) {
        t_prefill_all = kernel;
    } else if (this_thread > 0) {
        t_prefill = kernel;
    } else {
        __atomic_store_n(&g_prefill, kernel, __ATOMIC_RELAXED);
    }
}

// The pieces' side lane (the piece shadow): a per-thread stream and events, rebuilt when the
// calling thread's device changes (a thread is bound to one device at a time; a changed device
// means the previous one's lane was fenced at its last call, so nothing of it is in flight).
struct ShadowLane {
    int device = -1;
    cudaStream_t side = nullptr;
    cudaEvent_t fence = nullptr;    // orders the side with the compute stream, in and out
    cudaEvent_t copied[2] = {};     // a half's staging slots and arrays ready (side records)
    cudaEvent_t done[2] = {};       // a half's piece launch finished (compute records)
};

thread_local ShadowLane t_lane;

static void shadow_lane_release(ShadowLane & ln) {
    if (ln.side) cudaStreamSynchronize(ln.side);
    for (int i = 0; i < 2; i++) {
        if (ln.copied[i]) cudaEventDestroy(ln.copied[i]);
        if (ln.done[i]) cudaEventDestroy(ln.done[i]);
    }
    if (ln.fence) cudaEventDestroy(ln.fence);
    if (ln.side) cudaStreamDestroy(ln.side);
    ln = ShadowLane();
}

static bool shadow_lane_ready(ShadowLane & ln, int device) {
    if (ln.device == device) {
        return true;
    }
    shadow_lane_release(ln);
    if (cudaStreamCreateWithFlags(&ln.side, cudaStreamNonBlocking) != cudaSuccess) {
        ln.side = nullptr;
        return false;
    }
    const unsigned ef = cudaEventDisableTiming;
    bool ok = cudaEventCreateWithFlags(&ln.fence, ef) == cudaSuccess;
    for (int i = 0; i < 2 && ok; i++) {
        ok = cudaEventCreateWithFlags(&ln.copied[i], ef) == cudaSuccess
             && cudaEventCreateWithFlags(&ln.done[i], ef) == cudaSuccess;
    }
    if (!ok) {
        shadow_lane_release(ln);
        return false;
    }
    ln.device = device;
    return true;
}

// Every piece of a prefill over a tiered pool, one launch each in piece order: the same cuts,
// kernels and order as the serial loop, so the same bits. With `set_stride` > 0 and more than
// one piece (the piece shadow), piece j's build and copy run on a side lane into the half
// j & 1 of the staging slots (the half's first slot is `par * cap`) and of the walk arrays
// (`set_stride` ints a parity's set spans), overlapping the previous piece's attention launch;
// the halves stay coherent through per-parity events: the copy waits its half's last launch
// (done) and the launch waits its half's copy (copied), and the lane is fenced to the compute
// stream at both ends of the call so it never reads the caller's scratch after this node.
// `set_stride` 0 or one piece: the serial order on the compute stream, one half.
int legion_paged_attn_pieces(const legion_paged_attn * p, int32_t hbm_blocks, int32_t cap,
                             int32_t pieces, int32_t set_stride, int32_t * src, void * stream) {
    if (pieces <= 0 || cap <= 0) {
        return 0;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pieces == 1 || set_stride <= 0) {
        for (int j = 0; j < pieces; j++) {
            legion_paged_attn q = *p;
            q.piece = j;
            paged_piece_build<<<1, BUILD_THREADS, 0, st>>>(q, hbm_blocks, cap, j, src, 0);
            if (p->compact) {
                paged_piece_copy<true><<<dim3(cap, COPY_PARTS), 256, 0, st>>>(q, src, 0);
            } else {
                paged_piece_copy<<<dim3(cap, COPY_PARTS), 256, 0, st>>>(q, src, 0);
            }
            if (cudaGetLastError() != cudaSuccess) {
                return 2;
            }
            const int rc = legion_paged_attn_launch(&q, stream);
            if (rc != 0) {
                return rc;
            }
        }
        return 0;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !shadow_lane_ready(t_lane, device)) {
        return 2;
    }
    ShadowLane & ln = t_lane;
    // After whatever the compute stream ran before (the pools, the last group's launches).
    if (cudaEventRecord(ln.fence, st) != cudaSuccess
        || cudaStreamWaitEvent(ln.side, ln.fence, 0) != cudaSuccess) {
        return 2;
    }
    for (int j = 0; j < pieces; j++) {
        const int par = j & 1;
        const size_t so = (size_t)par * (size_t)set_stride;
        legion_paged_attn q = *p;
        q.piece_blk = p->piece_blk + so;
        q.piece_ent = p->piece_ent + so;
        q.piece_n = p->piece_n + so;
        q.piece_cnt = p->piece_cnt + so;
        q.piece = j;
        const int slot_base = par * cap;
        // The half's arrays and slots are free once its last piece's launch is done (the
        // event's first use, unrecorded, waits for nothing).
        if (cudaStreamWaitEvent(ln.side, ln.done[par], 0) != cudaSuccess) {
            return 2;
        }
        paged_piece_build<<<1, BUILD_THREADS, 0, ln.side>>>(q, hbm_blocks, cap, j, src + so, slot_base);
        if (p->compact) {
            paged_piece_copy<true><<<dim3(cap, COPY_PARTS), 256, 0, ln.side>>>(q, src + so, slot_base);
        } else {
            paged_piece_copy<<<dim3(cap, COPY_PARTS), 256, 0, ln.side>>>(q, src + so, slot_base);
        }
        if (cudaGetLastError() != cudaSuccess
            || cudaEventRecord(ln.copied[par], ln.side) != cudaSuccess
            || cudaStreamWaitEvent(st, ln.copied[par], 0) != cudaSuccess) {
            return 2;
        }
        const int rc = legion_paged_attn_launch(&q, stream);
        if (rc != 0) {
            return rc;
        }
        if (cudaEventRecord(ln.done[par], st) != cudaSuccess) {
            return 2;
        }
    }
    // The last piece's launch waited its half's copy event, so the lane holds nothing after
    // this point: every side operation is a join the compute stream passed through (which
    // keeps the sequence legal under graph capture, if this group is ever captured).
    return 0;
}

// The QSA host-copy entry (copy_host_blocks, #1529): build and copy one piece's block table and
// staging copies, no attention launch (the table is read by later steps). `slot_base` 0: the
// compute stream's own half, the same kernels and cuts as the pieces' serial loop.
int legion_paged_attn_piece(const legion_paged_attn * p, int32_t hbm_blocks, int32_t cap,
                            int32_t piece, int32_t * src, void * stream) {
    cudaStream_t st = (cudaStream_t) stream;
    legion_paged_attn q = *p;
    q.piece = piece;
    paged_piece_build<<<1, BUILD_THREADS, 0, st>>>(q, hbm_blocks, cap, piece, src, 0);
    if (p->compact) {
        paged_piece_copy<true><<<dim3(cap, COPY_PARTS), 256, 0, st>>>(q, src, 0);
    } else {
        paged_piece_copy<<<dim3(cap, COPY_PARTS), 256, 0, st>>>(q, src, 0);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int legion_paged_attn_launch(const legion_paged_attn * p, void * stream) {
    if (p->n_head_kv <= 0 || p->n_head % p->n_head_kv != 0) {
        return 1;
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (p->compact) {
        return legion_paged::launch_compact(*p, st);
    }
    switch (p->d) {
        case 128: return legion_paged::launch_dim<128>(*p, st);
        case 256: return legion_paged::launch_dim<256>(*p, st);
        case 512: return legion_paged::launch_dim<512>(*p, st);
        default: return 1;
    }
}

int legion_paged_attn_launch_part(const legion_paged_attn * p, int32_t n0, int32_t part, void * stream) {
    if (p->n_head_kv <= 0 || p->n_head % p->n_head_kv != 0) {
        return 1;
    }
    if (p->compact) {
        if (part != 1) {
            return 0;
        }
        legion_paged::t_part_info[0] = LEGION_PART_COMPACT;
        legion_paged::t_part_info[1] = -1;
        legion_paged::t_part_info[2] = p->n_tok;
        return legion_paged_attn_launch(p, stream);
    }
    cudaStream_t st = (cudaStream_t) stream;
    switch (p->d) {
        case 128: return legion_paged::launch_part_dim<128>(*p, n0, part, st);
        case 256: return legion_paged::launch_part_dim<256>(*p, n0, part, st);
        case 512: return legion_paged::launch_part_dim<512>(*p, n0, part, st);
        default: return 1;
    }
}
