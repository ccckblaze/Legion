# AC922 memory channels, interleaving and C2C read supply

This page answers a question that comes up whenever the host side of a decode window looks slow:
*can we place data so that reads spread over every memory channel and run in parallel?* On POWER9
that is already decided by hardware, and the interesting consequence is the opposite of what the
question implies.

Measured on the AC922 (2x POWER9, 6x V100 16GB, CUDA 12.4), 2026-12-01. Reproduce with the tools at
the bottom. The CPU arms are cheap; the GPU arms need free VRAM, and production leaves only
0.6-1.6 GiB per card, hence the small buffers.

## 1. Channel population is asymmetric

Each MBA instance in the Nest memory controller map is one physical DDR4 channel, and
`PM_MBA<i>_CLK_CYC` only runs where a DIMM is present, so the clock counter reads out the population
directly:

| node | cards | DIMM capacity | channels with clock | channels idle | CPU read peak |
|---|---|---|---|---|---|
| node0 | GPU0, GPU1, GPU2 | 192169 MiB = 6 x 32 GiB | MBA0, 1, 3, 4, 5, 6 | **MBA2, MBA7 (empty slots)** | 101.7 GB/s (16 threads) |
| node8 | GPU3, GPU4, GPU5 | 261726 MiB = 8 x 32 GiB | MBA0 .. MBA7 all live | none | 152.4 GB/s (32 threads) |

Both sockets run the same 2.658 GT/s per channel, so node0's ceiling is 6/8 of node8's. The measured
CPU-side ratio (101.7 / 152.4 = 0.67, against 0.75 from channel count alone) is slightly worse,
because a socket also has to serve its own GPUs over C2C.

Do not count DIMMs from `/proc/device-tree/memory@*`: most entries there are GPU HBM aperture
windows, not sticks.

## 2. Interleaving is automatic, fine-grained, and applies to every requester

Per-channel share of read traffic while a *single thread* streams reads out of locally bound memory:

| load | node | per-channel share |
|---|---|---|
| 1 CPU thread, local read | node8 | 12.4 / 12.4 / 12.6 / 12.4 / 12.7 / 12.4 / 12.6 / 12.4 % |
| 1 CPU thread, local read | node0 | 13.0 / 13.1 / - / 23.9 / 13.0 / 13.2 / 23.8 / - % |
| 16 CPU threads, local read | node0 | 14.5 / 14.6 / - / 20.9 / 14.6 / 14.6 / 20.9 / - % |
| GPU DMA (pinned H2D) | node0 | 13.0 / 13.0 / - / 24.0 / 12.9 / 13.0 / 24.1 / - % |

Three things follow, and together they are the point of this page.

- **One core running one linear stream already uses every populated channel.** The firmware interleave
  is finer than a cache line group, so nothing software could do would spread reads further. On node8
  the split is exact (theoretical 12.5%).
- **On node0 the two empty channels are folded, not wasted.** MBA3 and MBA6 carry about 1.8x the
  others under light load, because the address bits that would select MBA2/MBA7 fold onto neighbours.
  Under heavy load that ratio relaxes to 1.44x, so the folded channels are *not* a hotspot that
  saturates first; the socket simply has less total supply.
- **GPU reads use the same interleave.** The DMA share map is identical to the single-thread CPU map,
  so a card pulling experts over C2C already fans across all channels of its own node.

There is no channel-selection API on this platform: no `madvise`, no `move_pages`, no binding option
that lands a page on a chosen MBA. Placement software can choose *node*, never *channel*.

## 3. What a card actually gets out of the host

Pinned host-to-device reads, 96 MiB buffer, sustained loop (`c2cbench`):

| arm | cards | host memory | GB/s per card | socket aggregate |
|---|---|---|---|---|
| A | GPU0 | node0 (local) | 46.14 | 46.1 |
| C | GPU3 | node8 (local) | 46.89 | 46.9 |
| E | GPU0 + GPU1 | node0 (local) | 40.88 / 41.03 | 81.9 |
| F | GPU3 + GPU4 | node8 (local) | 46.55 / 46.55 | 93.1 |
| B | GPU0 | node8 (cross socket) | 42.40 | 42.4 |
| G | GPU0 + GPU1 | node8 (cross socket) | 26.74 / 25.80 | 52.5 |
| H | GPU3 + GPU4 | node0 (cross socket) | 24.73 / 22.83 | 47.6 |

Read the single-card rows first: 46-47 GB/s against a 68.5 GB/s per-card link figure. A single card
never approaches the memory ceiling of its node, so the asymmetry from section 1 is invisible at
concurrency 1.

Concurrency 2 is where the node starts to matter: node8 keeps 46.55 GB/s per card (-0.7%) while
node0 falls to ~40.9 (-11%). That is memory supply becoming a second constraint, not the link.

Cross socket loses at every concurrency, and loses heavily when two cards try it at once (-35% to
-51% per card): the socket-to-socket hop has less capacity than two cards need. **Moving data to the
other node to buy parallelism is net negative**, which closes the recurring idea of parking node0's
expert arena on the roomier node8.

## 4. Consequences for the production shape

Production runs GPU0, GPU1 (node0) and GPU3, GPU4 (node8): two cards per node, each card's expert
arena pinned to its own node. Given the numbers above:

- Worst case host demand on node0 is ~82-92 GB/s against ~102 GB/s of CPU-side supply, 10-20%
  headroom. On node8 it is ~93 against ~152, 40% headroom. The layout is correct but **not
  symmetric**, and any plan that puts a third full-speed card on node0 hits the memory wall first.
- Real decode windows are nowhere near that. The deep-window C4 case in
  [ac922-decode-window-anatomy.md](ac922-decode-window-anatomy.md) uses 23.2 GB/s of link across four
  cards, 8% of the link roof. Channel count is not the constraint on tokens/s today.
- Per-NUMA redundancy of hot experts (space for time) buys nothing on the read path either: reads are
  already spread over all local channels, and duplicating into the far node converts local traffic
  into cross-socket traffic.

The one action this page supports is a hardware one: filling MBA2 and MBA7 on node0 with two more
32 GiB sticks makes the sockets symmetric and lifts node0's ceiling by about a third. That is an
inventory decision, not a code change, and nothing in Legion needs to change for it.

## 5. Reproducing

Build the two probes on the machine (verified with the base gcc 8.5 and CUDA 12.4 `nvcc`; from the repo root):

```
cc -O2 -mcpu=power9 -mtune=power9 -o eval/bwread eval/bwread.c -lpthread
nvcc -O2 -o eval/c2cbench eval/c2cbench.c -lcuda     # or: cc -O2 -I/usr/local/cuda-12.4/include -o eval/c2cbench eval/c2cbench.c -lcuda
./eval/chm.py clk 3                                   # DIMM population per socket, straight off the MBA clocks
./eval/bw-share.sh 8 16 2 10                          # saturate node8, watch the eight channels split evenly
./eval/bw-pair.sh 88 0 0 1 8                          # two node0 cards against node0 memory at once
```

The drivers find `chm.py` and the binaries next to themselves (`BD` overrides), so build in `eval/` and run them from there.
The GPU arms want <=96 MiB of device buffer because a running engine leaves only 0.6-1.7 GiB free per card.

| tool | what it does |
|---|---|
| `perf stat -a --per-socket -x, -e nest_mba<i>_imc/PM_MBA<i>_READ_BYTES/` | per-channel read counts. `--per-socket` is required: `-C 0` or `-C 88` binds to one chip only and silently zeroes the other. Keep groups to <=8 events; 24 events in one call mis-attributes |
| [eval/chm.py](../eval/chm.py) | `chm.py clk\|read\|write <sec>` - formats the eight channels per socket into counts/s and share. `clk` is how the population in section 1 was read out |
| [eval/bwread.c](../eval/bwread.c) | CPU streaming reads (one volatile load per 64 B line), run under `numactl --cpunodebind=N --membind=N` |
| [eval/c2cbench.c](../eval/c2cbench.c) | sustained pinned H2D reads through the CUDA driver API, run under `numactl --membind=M`. Device buffers stay <=96 MiB so the arms fit next to a running engine |
| [eval/bw-arm.sh](../eval/bw-arm.sh) / [eval/bw-share.sh](../eval/bw-share.sh) | one CPU arm, and a saturated node with the channel share sampled alongside |
| [eval/bw-pair.sh](../eval/bw-pair.sh) | two cards against one host node at once (sections 3 and 4) |

The Nest counters are unit-ambiguous on this kernel (a per-CPU calibration suggests ~29 B/count, a
GPU expert-read scenario ~64 B/count), so **only shares and differences between runs are used here**;
absolute bandwidth comes from the timed programs. That is why the tables quote GB/s from
`bwread`/`c2cbench` and percentages from the PMU.
