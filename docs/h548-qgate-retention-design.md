# h548 — the Q+gate retention: design, correctness argument, and the gate that kills it

**Status: card-free design (0 builds, 0 card, 0 model loads). Dev `0a1a2e02f`, builder `5cb254b6`.**
**Verdict: DELETED under h535's rule — not because the graph demands the double fetch (it
does not), but because retention cannot reach the 79.28 ms ship criterion. The row stands (a §6
price). The copy-class arithmetic below is the record.**

Target as drafted: 32 copies → 16, 767.97 MiB → 384 MiB, 158.56 ms → ~79.28 ms = 1.59 % of the
4,975.50 ms pp512 window.

## 1 · The call site and the lifetime

The copy is issued in the buffer vtable, not in the launcher:

- **`ggml/src/ggml-gaudi/ggml-gaudi.cpp:351`**, inside
  `ggml_backend_gaudi_buffer_impl::get_tensor` (`:336`):
  `gaudi_session_copy_d2h(from_buffer(buffer)->fd, data, (uint64_t) tensor->data + offset, size)`.
- Driven by the framework, per CPU-split input: `ggml/src/ggml-backend.cpp:2121` →
  `ggml_backend_tensor_copy` (`:832`) → the host-destination branch `:841-842` →
  `ggml_backend_tensor_get`.
- The destination `data` is the scheduler's **input copy**: `ggml_dup_tensor_layout` at
  `ggml-backend.cpp:1788`, keyed `(hash(src), backend_id, cur_copy)` at `:1794`, one object per
  *source tensor*. The two readers' sources are different tensors — `Qcur_reshaped-3` (the Q
  view, `src/models/qwen35.cpp:287`) into SPLIT #32, and `Qcur_full-3 (view)` (the gate view,
  `qwen35.cpp:301`) into SPLIT #38 — so the scheduler allocates two different destinations and
  re-copies for each. The pp512 sched dump confirms the shape: producer node #204
  `MUL_MAT` → `Qcur_full-3 (24M) [GAUDI] use=2,c=1`; #206 `RMS_NORM` in CPU split #32;
  #234 `CONT`/#235 `SIGMOID` in CPU split #38; splits #33–#37 (2 GAUDI + 2 CPU) between.
- **The lifetime that would have to change** is the destination's: the gallocr ends an
  input-copy's life at its single consumer (split #32). Its bytes are then free for any later
  CPU tensor — the ROPE outputs of splits #34/#36, `gate_reshaped`, `gate_sigmoid`. Retaining
  *that* buffer is exactly h36's unsound hold (`plans/h36-pair-launch-tower.md:175-181`): the
  allocator reuses a buffer at its last consumer, and the GAUDI backend has **no write set for
  CPU-op writes**, so it cannot see the corruption.
- **The source is different and is safe.** `Qcur_full` is live from node #204 to its last
  consumer (split #38): `use=2` means the allocator cannot hand its bytes to any other tensor
  in the interval. That, plus the producer having retired (the scheduler synchronizes the
  input backend at `ggml-backend.cpp:2115`; `get_tensor` also drains at `ggml-gaudi.cpp:347`),
  is the write-free interval. Splits #33–#37 write `Qcur_normed`, `Qcur`/`Kcur` (ROPE) and the
  KV cache — none overlaps `[Qcur_full->data, +ggml_nbytes(Qcur_full))`.

## 2 · The design (one slot, backend-owned)

In `get_tensor`, before the copy:

1. Resolve the **root**: walk `tensor->view_src` to the base tensor; key the slot by
   `(root->data, ggml_nbytes(root))` — the full 24 MiB Q+gate buffer, not either view.
2. A **backend-owned** host slot (one per fd, `posix_memalign` 24 MiB + 1 KiB, mapped once,
   freed at device teardown). It is *not* gallocr memory, so no CPU-op write can land in it.
   One slot suffices: each full-attn layer's `Qcur_full` has a distinct VA, so the slot is
   refilled at every layer; eviction is "any non-matching key".
3. **Serve**: split the requested byte range into covered/uncovered against the slot's recorded
   coverage; `memcpy` the covered part out, `gaudi_session_copy_d2h` the remainder. The two
   requests are the two halves of one root — `[0, full-1024)` and `[1024, full)` with
   `full = 25,165,824 B`, `view nbytes = 25,164,800 B = full - 1024` — so the second read's
   uncovered tail is exactly **1024 B** (a fast bounce-path copy, no map/unmap).
4. **Fill** (on a miss): perform the normal d2h into `data`, then `memcpy` `data → slot` and
   record coverage. Two host memcpys per pair: one in, one out.

**Invalidation** uses the facility that already exists on the measured carrier: the variadic
dispatch records every **output** range directionally in `batch_writers_`
(`gaudi-launch-hlthunk.cpp:1509-1511`, `t >= d.n_inputs` marks outputs; `wrote` distinguishes
RAW from the WAR input records). The pp512 profile is the batch carrier (738 `pass,batch` rows),
so this set is live. A cumulative write generation at the same site (outputs survive the
per-pass `clear()` at `:4484`) invalidates the slot on any overlap. The falsifier "the backend
cannot observe the write" does **not** fire: it can, without a framework hook.

## 3 · The correctness argument

The retained copy may serve a later `get_tensor` **iff** (a) the slot is backend-owned, (b) it
is keyed by the root producer range, and (c) no dispatched op output has overlapped that range
since the fill. Given (a)–(c):

- **Who may write between the readers.** Only an op whose *output* is the root range. The graph
  has exactly one such node (`attn_q` MUL_MAT, #204), which has already retired and is drained
  before the first copy. Splits #33–#37 write other tensors. Independently, the allocator's
  static-lifetime rule forbids any other tensor from owning the range while `Qcur_full` is live
  (last use = split #38), so even an unnoticed write is impossible — (c) is a belt, (b) is the
  braces.
- **Byte identity.** Both requests are raw byte ranges of one root; `get_tensor` copies
  `nbytes` from `tensor->data`, which `ggml_new_tensor_impl` already offset by `view_offs`
  (`ggml.c:1819-1822`). The retained bytes are the device bytes; the uncovered 1024 B is a
  fresh copy. No stride approximation enters the compare.
- **What is deleted:** retaining the scheduler's destination, and any "hold and re-read" of
  gallocr memory (h36).

## 4 · The pre-card gate (numeric) — and why it kills the design

**(a) Ownership/writer census (card-free, cost 0).** From the pp512 sched dump: 16/16 full-attn
layers have exactly one producer of `Qcur_full-{L}` with `use=2`, the readers are the pair
(CPU split #32, CPU split #38), split distance 6, and **0/16 layers** name `Qcur_full` or a
view of it as a destination in splits #33–#37. Result: 16/16 pass — the graph does **not**
demand the double fetch. (Falsifier: a layer with a third consumer or an intervening writer ⇒
versioning required.)

**(b) Arithmetic gate (card-free, from the measured copy rows).** One 24 MiB d2h is 4.929 ms
(`h531_prof512` rows: 25,164,800 B), and the nested api rows show its composition:
`hlthunk_host_memory_map` **1.85 ms** + LIN_DMA **1.66 ms** (15.1 GB/s) +
`hlthunk_memory_unmap` **1.49 ms**. The persistent-mapped staging path (`copy_stage_max`) is
capped at 4 MiB (`gaudi-hlthunk-session.cpp:481`), so 24 MiB always pays the map/unmap.

Per layer, the sound two-copy slot replaces one 4.93 ms d2h with two ~24 MiB host memcpys plus a
1 KiB d2h. At the measured DMA rate (15.1 GB/s per leg, consistent with the 2 MiB bounce copies
at 0.261 ms):

| | ms/layer | × 16 | % of 4,975.50 |
|---|---|---|---|
| status quo (2 d2h) | 9.86 | 157.8 | 3.17 |
| sound retention (d2h + 2 memcpy) | 8.30 | 132.8 | **saves 25.0 = 0.50 %** |
| unsound retention (1 memcpy, retained dest) | 6.60 | 105.6 | saves 52.2 = 1.05 % |
| bar | — | **79.28** | **1.59 %** |

Break-even for the sound design needs one 24 MiB host memcpy ≤ 1.22 ms (**≥ 20.6 GB/s**) so the
two legs plus the tail clear 4.93 ms. The measured DMA is 15.1 GB/s and the bounce round trip is
~15 GB/s per leg; the h216 canary's 21.1 GB/s is a 4 KiB L1-resident range, not a 24 MiB DRAM
copy. No evidence supports ≥ 20.6 GB/s. **Gate target: the design lives only if a 24 MiB
host-to-host memcpy measures ≤ 1.22 ms on the card host; otherwise close.** (Even the unsound
1.05 % ceiling is below the 1.59 % bar, so the census cannot rescue it.)

**(c) Exact-byte rung and text arm** would be required in `tests/gaudi-bringup.cpp` (compare two
independent copies) and a default-OFF knob — they are not built; the arithmetic closes first.

## 5 · Verdict and what survives

- **Deleted under the rule.** The graph does not demand the double fetch (the interval is
  write-free and the source range is allocator-live), but retention only converts a 4.93 ms
  d2h into two host memcpy legs of the same order. The 79.28 ms bar assumed the second read is
  *free*; it is not. The 158.56 ms stands as the §6 row.
- **The live lever this analysis found (not retention).** 3.34 of the 4.93 ms per copy is
  `hlthunk_host_memory_map` + `hlthunk_memory_unmap`, not data movement. Raising
  `copy_stage_max` (`gaudi-hlthunk-session.cpp:481`) so the 24–50 MiB copies bounce through the
  persistent mapped staging buffer is byte-identical, needs no correctness argument, and the
  model says ~1.6 ms per copy (32 copies of this family ≈ 53 ms = 1.07 %; the whole d2h class
  is larger). It needs a build — a follow-on behind h552, not this lane.

## Provenance

`ggml-gaudi.cpp:336,351`; `ggml-backend.cpp:832,842,1788,1794,2115,2121`; `qwen35.cpp:278-305`;
`gaudi-hlthunk-session.cpp:481,518-544`; `gaudi-launch-hlthunk.cpp:1509-1511,1666,4484`;
h531 profile `run_logs/gaudi/device/h531_prof512.2d88d855c.{csv,log}` (class window 4,975.50 ms,
table `2d88d855c`); h36 allocator rule `plans/h36-pair-launch-tower.md:175-181`; h196
`RMS_STRIDED` sub-bar (`plans/h196-rmsnorm-device-oracle-handover.md`).
