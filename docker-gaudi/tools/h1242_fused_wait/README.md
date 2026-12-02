# h1242 - fused wait_idx + program chunk: the card-free stub (GATE PASS on the count, lane CLOSED on the price)

Dev `68a99fab73` (every launcher line cited below is byte-identical from `ebcf9fa8d1`), builder `eb8e4112`, plan
`plans/h1242-partition-chunk-cost-handover.md`. `h1242_fused_wait_proto.cpp` builds the wait_idx CB, the partition
program CB and the fused CB with the dev tree's OWN emitters (`cb::builder`, `tpc::build_program`) and re-states the
launcher's chunk ledger push for push: 26 checks, exit 0 (`run_check.txt`; `golden.txt` pins 4 stream hashes).

**Proves on the host.** Knob-off reproduces the card's 2.50 counted chunks per added partition; fused = 1.50 <= 1.6;
fused bytes == wait_idx CB ++ partition CB byte for byte (3,264 B = 1,544 + 1,608 + pad); two `tpc_execute`, both
eng-barriered, icache wait_idx -> program; the carry on the wait_idx half only; pp512, split-K prefill and the
column-split prefill body byte-identical with the knob on; un-hinted ops keep every chunk; the tid_base plant moves
the golden. **Cannot prove:** that a two-`tpc_execute` CB executes on the card (no rung in the tree does it); that
the QMAN fetches a 3.3 KB CB; that the 0.24-0.53 us/chunk is per chunk-entry, not per kernel launch; the per-kind
census at the tip (never printed); the token.

**Census per added decode partition** (counter `g_l10.chunks` = `batch_chunks_.size()`, the L10 census line; card row
`h1238d_bench_{A_def,A_p18}.9b8728e16d.log`: +511,254 / 320 steps / 640 added = 2.50):

| kind | per added partition | push site (`ggml/src/ggml-gaudi/gaudi-launch-hlthunk.cpp`, by content) |
|---|---|---|
| program | 1.00 | the per-partition loop's `batch_push_keyed(pkey, part_cb, cb_size, p.qid)`; `arena_push_keyed` records a `batch_chunks_` entry on a hit AND on a miss |
| wait_idx | 1.00 | the partition loop's `batch_push_wait_idx(qid, dcore, widx, carry)` ("One wait chunk per queue, not one per (partition, dep)"); gate's new queues spin on norm, up's new queues push a publish-only chunk (empty `widx`, carry = gate's word) |
| index data block | **0.00 counted** (0.50 blocks) | `batch_push_data` -> `arena_push(bytes, n, UINT32_MAX)`: the `qid != UINT32_MAX` guard keeps it out of `batch_chunks_` |
| tail signal | 0.50 | `batch_publish_tails` -> `batch_push_publish`: one per QUEUE per pass with a pending word; 5 new queues x 64 passes/step |
| sum | **2.50** -> fused **1.50** | the fusion absorbs the wait chunk (1.0); the program chunk and the tail stay |

x = 0.00, y = 0.50 (the plan's "x + y = 0.5" holds with x = 0). y = 0.5 iff one gate/up pair shares a pass (two pairs
per pass read 2.25). Card census to expect: dwait 640, dop 640, dpub 320 per step (960 fused vs 1,598 today).

**Plants** (each must FAIL the golden; the lines are from `run_check.txt`):
- A "the carry on the program half" (the plan's literal wording) -> `[FAIL] up p16 fused chunk: wait_idx publish-only, carry PRESENT on the wait half -- wait half carry record is EMPTY, expected present`
- B a fusion that drops the wait -> `expected 2 tpc_execute launches in the fused chunk, found 1`
- C wait half without the eng barrier -> `tpc_execute #0 lacks the eng barrier (no kernel boundary)`
- D the gate `cols <= 1` alone -> fuses the column-split prefill body (dim1 = 1 at every n_tok): the pp512 chunk census moves.
The gate that holds: `parts_hint != 0 && index_space[1] <= 1` (the launcher has no `n_tok`; both hinted sites leave `index_space[1] = n_tok`).

**Price model.** c = 0.24-0.53 us per counted chunk (h1238's two A/Bs). p18 today: H = 1,598c; measured token -0.075 ms
=> device saving D = 1,598c + 0.075 = 0.46-0.92 ms. p18+fused: H = 960c; dT = -D + H = -638c - 0.075 ms = -0.23..-0.41 ms
=> **+0.37..+0.67 % tg64**: the plan's EQUAL band, under its +0.8 % SHIP bar and inside the 0.7-1.2 % same-arm spread.

**Re-open when:** a measured per-chunk cost >= 0.57 us (640c >= 0.36 ms, the bar), or evidence that the removed wait
chunk carries DEVICE time (then D grows with the fusion and the coupling above breaks).

**Rebuild + run on this dev box** (Git Bash; MSVC toolset 14.51.36231, VS 18 Community). The snapshot is dev source:
it lives in IGNORED `build_check/` and is never committed; `snapshot.sha256` pins the five dev files it was taken from.

```
T=h:/code/cpp/ml/llama-cpp-qnn-builder; DEV=h:/code/cpp/ml/llama.cpp/ggml/src/ggml-gaudi; PKG=$T/docker-gaudi/tools/h1242_fused_wait
mkdir -p $T/build_check/h1242/snapshot/vendor $T/build_check/h1242/obj && cd $T/build_check/h1242 && cp $PKG/{h1242_fused_wait_proto.cpp,golden.txt,snapshot_patch.py} .
cp $DEV/gaudi-cb.cpp $DEV/gaudi-cb.h $DEV/gaudi-tpc-desc.h $DEV/gaudi-launch.h snapshot/ && cp $DEV/vendor/gaudi2_packets.h snapshot/vendor/
(cd $DEV && sha256sum gaudi-cb.cpp gaudi-cb.h gaudi-tpc-desc.h gaudi-launch.h vendor/gaudi2_packets.h) | diff - $PKG/snapshot.sha256 && python -I snapshot_patch.py snapshot/gaudi-cb.cpp
printf '@echo off\r\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul 2>&1\r\nif errorlevel 1 (echo vcvars failed & exit /b 1)\r\ncl /nologo /std:c++17 /EHsc /O2 /W3 /utf-8 %%*\r\nexit /b %%errorlevel%%\r\n' > build_msvc.bat
cmd //c "H:\\code\\cpp\\ml\\llama-cpp-qnn-builder\\build_check\\h1242\\build_msvc.bat /nologo /D_CRT_SECURE_NO_WARNINGS /I snapshot /wd4201 /wd4200 /wd4996 /Fo:obj\\ /Fe:h1242_fused_wait_proto.exe h1242_fused_wait_proto.cpp snapshot\\gaudi-cb.cpp"
./h1242_fused_wait_proto.exe > run_check.txt; echo "exit=$?"; grep -c '\[PASS\]' run_check.txt    # exit 0, 26 PASS; --write-golden re-pins golden.txt
```
