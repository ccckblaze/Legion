# PR draft — dashboard: the web panel, hardware analysis on the TUI's data (DRAFT, not submitted)

Base: eel/291-conv-tier (0b0080fe). Head: ccckblaze/dash-migrate-1224 (ad987eb1).
Stack: 16 commits, 28 files, +2157/-233 (docs/ac922-dash-migrate-1224.md excluded).

## Title

dashboard: the cold tier, VRAM and host RAM panels on the web, over the TUI's data

## Body (English, for review before `gh pr create`)

The web dashboard grows on top of the terminal one: the same metrics, the same
semantics (rates between snapshots, 10 s peaks, n/a reasons), drawn where a
browser can stack them against the hardware.

What is new:

- Cold tier card: the conv-disk panel from the TUI, plus the disk named by
  sysfs (`conv_disk_desc`) and its kernel IO counters, so reads and writes
  against the tier are visible next to what the engine asked for.
- GPUs: every GPU on the host, not just the engine's (idle cards dimmed), laid
  out in even rows; each card's NUMA node; one compact meter row per GPU for
  memory bandwidth; line charts for bandwidth and links instead of gauges.
- VRAM split by holder: what Legion holds per part (weights, KV, states,
  experts, compute) against what else holds, from the engine's own layout
  (`header.vram_parts`).
- Host RAM split the same way (`ram`): one row per NUMA node from sysfs, one
  row for the whole host where the machine does not report nodes, joined with
  the load ledger (`header.host_ledger`) so the pinned expert arena, the KV
  host tier, saved states, host weights and TP buffers land on the node they
  were placed on. Ledger rows bound to no node fold into the host row, or get
  their own on a multi-node machine.
- Wall-time bars label their phases in place; the finished requests moved to a
  drawer on the Slots card; the spec card headlines the acceptance rate.

Server side: `hw::host_mem` samples the nodes (sysfs, `/proc/meminfo`
fallback), `hw::disk` names the block device behind a directory and reads its
IO counters, `tui::layout` builds the host ledger from the engine's load
report, `stats::ram_snap` joins the two. Every new field is `serde(default)`:
an old server's snapshot still renders, the new cards say they have no data.

Tests: `cargo test` on the POWER9 box (host_mem 6, stats, dashboard suites),
`node --test tests/web_dashboard.test.mjs` 25/25, and a live boot on the
production AC922 (4x V100, two NUMA nodes) for the panels' real shapes.

## Commit list (oldest first)

69110f14 hw: the disk a directory sits on, its kernel IO counters, and each GPU's NUMA node
6a374bb4 dashboard: the cold tier panel in the TUI and the web card
2263f5f0 dashboard: name the cold tier's disk and what it reads and writes, and the node each GPU is on
48b2de95 dashboard: one compact meter row per GPU for memory bandwidth
1d2b075c dashboard: show every GPU on the host, and lay the tiles out in even rows
266bfa0d dashboard: the bytes Legion holds on each GPU, so the web card can split them from other processes
c42474bd dashboard: line charts for memory bandwidth and links, a VRAM bar split between Legion and other, an acceptance rate headline on the spec card
5d55aa39 dashboard: split the VRAM bar into weights, KV, states, experts, compute
9210d60b dashboard: finished requests as a second-level page, tooltip tips that clamp to the viewport
ed73366f dashboard: the finished requests as a drawer on the Slots card, the engine step tile in the Requests card's place
a81806b0 dashboard: label the wall bar segments with their phase and share
7d7569a5 ac922: the picked gpu partition needs gpus mutable for the rank merge in the Ok arm
eaea76b3 dashboard: the VRAM bar's expert part is expert_slot_bytes total, not slots times it
e6c95b31 dashboard: MeteredEngine forwards conv_disk_desc, so the named disk survives the meter wrapper
9957f03c hw: the host's memory nodes, sysfs per node with a /proc/meminfo fallback
ad987eb1 dashboard: host RAM per NUMA node, Legion's ledger split against the machine's totals

## Round 12 (this session) — host RAM card

- Rust: `src/hw/host_mem.rs` (+6 tests), `snapshot.rs` (`ram`, `host_ledger`,
  `RamParts`/`HostLedger`/`RamNode`), `tui.rs` ledger from `report.host`,
  `stats.rs` `ram_snap` (+3 tests), `dashboard/tests.rs` initializers.
- Web: Host memory card between GPUs and Memory bandwidth; per-node stacked
  bar (experts/kv/states/weights/tp + other + cache + free), inline labels at
  >=8% share, legend in the card, right-aligned totals; single-node hosts get
  one `RAM` row, unbound ledger rows on NUMA hosts get `unbound`.
- Verified on the mock (both modes) in the browser; `node --test` 25/25;
  `cargo check --lib --tests` clean for these files on macOS (Linux-only API
  errors elsewhere are pre-existing).

## Pending before PR

- [ ] AC922 dev build: `cargo test host_mem stats dashboard` green on POWER9.
- [ ] User approval, then `gh pr create` against eel/291-conv-tier, @eelgaev.
