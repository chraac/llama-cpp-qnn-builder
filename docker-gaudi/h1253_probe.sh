#!/bin/bash
# h1253 item 4 -- the card proof that the three original blk128 bodies cannot
# be launched. dev 616fbdcd3e (the removal), builder b1b66e89 (+ the h1253
# compose/staging edits). NO build here; the caller syncs a built tree.
#
# The compose default is now the neutral token `blk128` (GGML_GAUDI_Q4_KERNEL),
# which keeps the blk128 decode dispatch; Q4_XD_IN_PLANE picks the body. The
# "flagless" arms below INHERIT the container env (do not `env -u` the knob the
# compose file now sets) -- so the default is proven THROUGH the compose
# transport, not against the binary's own default (the h1249 trap: `${VAR-}`).
# Every model arm attests hlthunk/card, 0 MOCK, 0 fault.
#
# Parts (ONE container each; run_device.sh ... -- ./h1253_probe.sh <rev> <part>):
#   mdfree   (b) .text md5 set (shipped 243 + built 244); (g) the three retired
#            names by-name load FAIL on a clean tree; (h) SPMU q4x on _xr by
#            name + smoke.                                          (0 model loads)
#   census   (a) flagless census 1B (-n 2, PASS_CACHE=0 -> 87/34) and 27B
#            (-n 64, PASS_CACHE default -> 552/257); (e) 1B text (03af4adb/78)
#            and 27B text (d7a04dbe/261, from the same traced 27B run).
#                                                         (2 x 1B + 1 x 27B)
#   bench    (d) flagless llama-bench -n 64 -r 5: 1B and 27B.    (1 x 1B + 1 x 27B)
#   knobs    (f) the removed values refuse (rc!=0, ERROR naming h1253) and the
#            accepted Q4_KERNEL spellings give xp 121 on the 1B.  (8 x 1B)
#   battery  (c) full test-backend-ops test -b GAUDI0.             (0 model loads)
#   guard    (i) decode_guard.sh over the census / bench / text logs above:
#            census (no ORIGINAL blk128 body at n_tok==1), tg64 band (mode
#            equal), text identical -- ONE exit code, which is this driver's.
#            Needs census + bench to have run (their logs are in $OUT) and the
#            stored flagless references (h1250/h1249/h1237 logs) on the card.
#                                                                    (0 model loads)
#
# The 27B goes LAST within a part (it is the load that can wedge a 14 GB host).
# Census + guard tooling is copied into build_gaudi/h1253_tools/ by the caller:
# launch_census.py, cli_text_diff.py and decode_guard.sh (the guard expects the
# two python tools beside itself).
set -u

WANT_REV="${1:-}"; PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> mdfree|census|bench|knobs|battery|guard" >&2; exit 1; }
case "$PART" in mdfree|census|bench|knobs|battery|guard) ;; *) echo "bad part '$PART'" >&2; exit 2 ;; esac

[ -d /mnt/build_gaudi ] || { echo "h1253_probe: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1253_probe: build_rev.txt='$REV' != '$WANT_REV*' -- refusing (re-sync)" >&2; exit 1 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1253_probe_${PART}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|ggml_abort'

note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
memavail() { awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  MemAvailable: $(memavail) MiB"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }

lut_gate() {
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() {
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! NO ATTESTATION in $1" >&2; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK in $1" >&2; return 1; }
    grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}
fault_gate() {
    if grep -aqE "$FAULT_RE" "$1"; then echo "  !! FAULT in $1:" >&2; grep -aEm3 "$FAULT_RE" "$1" >&2; exit 1; fi
}

# The compose transport delivers GGML_GAUDI_Q4_KERNEL=blk128 into this process.
knob_view() {
    note "  env at entry: GGML_GAUDI_Q4_KERNEL=[${GGML_GAUDI_Q4_KERNEL-<unset>}] " \
         "Q4_XD_IN_PLANE=[${GGML_GAUDI_Q4_XD_IN_PLANE-<unset>}] " \
         "Q4_XD_IN_PLANE_BIAS=[${GGML_GAUDI_Q4_XD_IN_PLANE_BIAS-<unset>}] " \
         "Q4_ROT=[${GGML_GAUDI_Q4_ROT-<unset>}]"
}

census() {  # <label> <logfile-stderr>
    python3 -I h1253_tools/launch_census.py "$1" 2>&1 | tee -a "$LOG"
    return "${PIPESTATUS[0]}"
}

# ----------------------------------------------------------------- mdfree ----
# The tar sync (no rsync on the dev box) MERGES build_gaudi/ into the remote
# tree, so stale *_gaudi2.o from earlier revs persist on the card. The plan's
# 5(g) trap: a stale .o of a deleted body would still load by name. Prune
# kernels/ to the authoritative shipped list the caller ships (one basename per
# line) before the by-name load test -- this is the CLEAN tree the staging
# exclusion (build_in_container.sh) produces on a fresh remote dir.
prune_kernels() {
    local f b removed=0
    [ -f h1253_shipped.txt ] || { note "  !! no h1253_shipped.txt -- cannot prune"; return 1; }
    for f in kernels/*_gaudi2.o; do
        [ -e "$f" ] || continue
        b=$(basename "$f")
        grep -qxF "$b" h1253_shipped.txt || { rm -f "$f"; removed=$((removed+1)); }
    done
    for f in kernels/*_gaudi2.tpcasm kernels/*_gaudi2.spill.txt kernels/*_gaudi2.compile.txt; do
        [ -e "$f" ] || continue
        b=$(basename "$f" | sed -E 's/\.(tpcasm|spill\.txt|compile\.txt)$//')
        grep -qxF "${b}.o" h1253_shipped.txt || rm -f "$f"
    done
    note "  pruned $removed stale kernel object(s); kernels/ now $(ls kernels/*_gaudi2.o 2>/dev/null | wc -l) .o"
}

mdfree() {
    local md5list="$OUT/h1253_md5set.$REV.txt" n_shipped n_built agg_shipped agg_built
    : > "$md5list"
    note "== prune the merged remote kernel tree to the shipped list $(stamp)"
    prune_kernels
    note "== (b) .text md5 set (text_md5 method) $(stamp)"
    n_shipped=$(ls kernels/*_gaudi2.o 2>/dev/null | wc -l)
    n_built=$(( n_shipped + $(ls kernels_excluded/*_gaudi2.o 2>/dev/null | wc -l) ))
    note "  shipped (kernels/): $n_shipped   built (+kernels_excluded/): $n_built"
    # per-object md5 over the shipped set
    python3 -I h1253_tools/text_md5.py kernels/*_gaudi2.o 2>/dev/null | sort -k5 | tee -a "$md5list" | tee -a "$LOG"
    # ANY excluded/built object beside it (the demoted fused body only)
    if ls kernels_excluded/*_gaudi2.o >/dev/null 2>&1; then
        note "  -- built-but-NOT-shipped (the demoted fused body; must not load) --"
        python3 -I h1253_tools/text_md5.py kernels_excluded/*_gaudi2.o 2>/dev/null | tee -a "$md5list" | tee -a "$LOG"
    fi
    # aggregates (method: md5 of the sorted per-object md5 hex lines) + the four key bodies
    agg_shipped=$(awk '{print $1}' <(grep -v kernels_excluded "$md5list") | sort | tr -d '\n' | md5sum | awk '{print $1}')
    agg_built=$(awk '{print $1}' "$md5list" | sort | tr -d '\n' | md5sum | awk '{print $1}')
    note "  aggregate shipped ($n_shipped): $agg_shipped"
    note "  aggregate built   ($n_built): $agg_built"
    for n in blk128shuf_xp blk128shuf_xr blk128bias_xr blk128bias; do
        note "  key gemv_q4_0_${n}: $(grep -a "gemv_q4_0_${n}_gaudi2.o\$" "$md5list" | awk '{print $1}')"
    done
    note "  retired present in kernels/ (must be 0): $(ls kernels/gemv_q4_0_blk128shuf_gaudi2.o kernels/gemv_q4_0_blk128shuf_rot_gaudi2.o kernels/gemv_q4_0_blk128bias_gaudi2.o 2>/dev/null | wc -l)"

    # (g) the three retired names, by-name load on the CLEAN kernel tree
    note "== (g) retired names by-name load (GAUDI_SPMU_Q4X_KERNEL, clean tree, xdip=0) $(stamp)"
    local gname gbase glog gerr grc
    for gname in gemv_q4_0_blk128shuf gemv_q4_0_blk128shuf_rot gemv_q4_0_blk128bias; do
        glog="$OUT/h1253_load_${gname}.$REV.log"
        env GAUDI_Q4X_NOSCHECK=1 GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
            GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_KERNEL="$gname" \
            GAUDI_Q4X_K=2048 GAUDI_Q4X_N=512 GAUDI_Q4X_PARTS=1 GAUDI_Q4X_MASK=0x1 GAUDI_Q4X_XDIP=0 \
            GAUDI_SPMU_RUNS=2 GAUDI_SPMU_WARMUP=0 \
            ./gaudi-bringup spmu_probe > "$glog" 2>&1
        grc=$?
        gerr=$(grep -am1 'kernel ELF not found' "$glog")
        note "  $gname: rc=$grc launched=$(grep -ac "launch trace: ggml_${gname} entry" "$glog") \$err=[${gerr:-none}]"
    done

    # (h) the SPMU q4x arm on a SHIPPED _xr body, by name (prefixed = the PB_BLK128 lookup)
    note "== (h) SPMU q4x on ggml_gemv_q4_0_blk128shuf_xr by name (xdip=1) $(stamp)"
    local xlog="$OUT/h1253_spmu_shuf_xr.$REV.log"
    env GAUDI_Q4X_NOSCHECK=1 GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
        GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf_xr \
        GAUDI_Q4X_K=17408 GAUDI_Q4X_N=5120 GAUDI_Q4X_PARTS=10 GAUDI_Q4X_MASK=0xF GAUDI_Q4X_XDIP=1 \
        GAUDI_SPMU_RUNS=100 GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_WARMUP=3 \
        ./gaudi-bringup spmu_probe > "$xlog" 2>&1
    note "  shuf_xr: $(grep -aoE 'hlthunk launcher: card "[^"]*"' "$xlog" | head -1) | " \
         "$(grep -aoE 'spot-check (PASS|FAIL) \([0-9]+ bad of [0-9]+\)[^|]*' "$xlog" | head -1) | " \
         "wall=[$(awk -F'|' '/^\[SPMU\] sweep *0 *\|/{gsub(/ /,"",$7);print $7;exit}' "$xlog")] us"
    grep -aq 'kernel ELF not found' "$xlog" && note "  !! shuf_xr load failed"

    note "== (h) smoke $(stamp)"
    ./gaudi-bringup smoke > "$OUT/h1253_smoke.$REV.log" 2>&1
    if grep -aqE 'card: HL2' "$OUT/h1253_smoke.$REV.log"; then
        note "  smoke PASS ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1253_smoke.$REV.log" | head -1))"
    else note "  !! smoke FAIL"; tail -20 "$OUT/h1253_smoke.$REV.log" | sed 's/^/   /' | tee -a "$LOG"; fi
}

# ---------------------------------------------------------------- census ----
census1b() {
    local so="$OUT/h1253_c1b_stdout.$REV.log" se="$OUT/h1253_c1b_stderr.$REV.log" rc
    note "== (a) 1B flagless census (-n 2, PASS_CACHE=0, Q8+OP trace) $(stamp)"
    env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=0 \
        ./llama-cli -m "$M1" -c 512 -p "$PROMPT" -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  1B rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    note "  body line: $(grep -am1 'Q4 decode body:' "$se" | cut -c1-140)"
    census "$se"; note "  1B census rc=$?"
    # (e) 1B greedy text
    local tlog="$OUT/h1253_text1b.$REV.log"
    note "== (e) 1B greedy text (-n 16) $(stamp)"
    ./llama-cli -m "$M1" -c 512 -p "$PROMPT" -n 16 --ignore-eos -ngl 99 --temp 0 -st > "$tlog" 2>&1
    attest "$tlog" >/dev/null || exit 1; fault_gate "$tlog"
    python3 -I h1253_tools/cli_text_diff.py "$tlog" "$tlog" --show 2>&1 | head -3 | tee -a "$LOG"
}

census27b() {
    local so="$OUT/h1253_c27b_stdout.$REV.log" se="$OUT/h1253_c27b_stderr.$REV.log" rc
    if wait_clean 24; then note "== (a/e) 27B flagless traced (PASS_CACHE default, -n 64) pre load=$(load1) $(stamp)"; else note "== (a/e) 27B flagless traced (host not quiet, load $(load1))"; fi
    note "  pre-load MemAvailable: $(memavail) MiB (27B needs ~14.6 GiB page cache)"
    env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st -v > "$so" 2> "$se"
    rc=$?
    note "  27B rc=$rc stdout=$(stat -c %s "$so") B stderr=$(stat -c %s "$se") B"
    attest "$se" >/dev/null || exit 1; fault_gate "$se"; fault_gate "$so"
    note "  body line: $(grep -am1 'Q4 decode body:' "$se" | cut -c1-140)"
    census "$se"; note "  27B census rc=$?"
    note "== (e) 27B greedy text (from the traced stdout; cli_text_diff strips chatter)"
    python3 -I h1253_tools/cli_text_diff.py "$so" "$so" --show 2>&1 | head -3 | tee -a "$LOG"
    # ONE log carrying both the stderr attestation and the generated text: the
    # guard's text dimension rejects a log without the card attestation, and the
    # traced run splits stdout/stderr (h1270).
    cat "$se" "$so" > "$OUT/h1253_c27b_text.$REV.log"
}

# ----------------------------------------------------------------- bench -----
bench() {  # <label> <model> -n 64 -r 5 ...
    local id="$1" model="$2"; shift 2
    local log="$OUT/h1253_bench_${id}.$REV.log" rc tg
    [ "$id" = 27b ] && { if wait_clean 24; then note "== (d) bench $id pre load=$(load1) $(stamp)"; fi; }
    note "== (d) flagless llama-bench $id $(stamp)"
    ./llama-bench -m "$model" -n 64 -r 5 -ngl 99 -lm dio > "$log" 2>&1
    rc=$?
    note "  bench $id rc=$rc log=$(basename "$log")"
    attest "$log" || exit 1; fault_gate "$log"
    tg=$(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1)
    note "  $id tg64 = ${tg:-MISSING}"
    note "  $(sed -E 's/\x1b\[[0-9;]*m//g' "$log" | grep -a '^build:' | head -1 | cut -c1-100)"
    [ -n "$tg" ] || { note "  !! no tg64 row for $id"; exit 1; }
}

# ----------------------------------------------------------------- knobs -----
# gate_arm: accepted Q4_KERNEL spelling -> expect xp 121 (PASS_CACHE default ON)
gate_arm() {  # <id> <value>
    local id="$1" val="$2" rc xp
    local log="$OUT/h1253_gate_${id}.$REV.log"
    env GGML_GAUDI_Q4_KERNEL="$val" GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PASS_CACHE=1 \
        ./llama-cli -m "$M1" -c 512 -p "$PROMPT" -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    rc=$?
    xp=$(grep -ac 'launch trace: ggml_gemv_q4_0_blk128shuf_xp entry' "$log")
    note "  gate $id Q4_KERNEL='$val' rc=$rc xp_entries=$xp forced=$(grep -aci 'force.*kernel\|forced kernel' "$log")"
    attest "$log" >/dev/null || exit 1; fault_gate "$log"
}

refuse_arm() {  # <id> <VAR=VAL>
    local id="$1" assign="$2" rc err
    local log="$OUT/h1253_refuse_${id}.$REV.log"
    env "$assign" ./llama-cli -m "$M1" -c 512 -p "$PROMPT" -n 2 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    rc=$?
    err=$(grep -am1 'REMOVED Q4 blk128 control knob' "$log")
    note "  refuse $id [$assign] rc=$rc (want !=0) ERROR=[${err:+present}]"
    case "$err" in *h1253*) note "    ERROR names h1253: YES" ;; *) note "    !! ERROR does not name h1253" ;; esac
}

knobs() {
    note "== (f) removed values REFUSE (rc!=0, ERROR naming h1253) $(stamp)"
    refuse_arm plane0  'GGML_GAUDI_Q4_XD_IN_PLANE=0'
    refuse_arm bias    'GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=1'
    refuse_arm rot     'GGML_GAUDI_Q4_ROT=1'
    note "== (f) accepted Q4_KERNEL spellings -> xp 121 on the 1B (PASS_CACHE default) $(stamp)"
    gate_arm blk128        'blk128'
    gate_arm g_shuf        'ggml_gemv_q4_0_blk128shuf'
    gate_arm g_xp          'ggml_gemv_q4_0_blk128shuf_xp'
    gate_arm g_xr          'ggml_gemv_q4_0_blk128shuf_xr'
    gate_arm bare_shuf     'gemv_q4_0_blk128shuf'
}

# ---------------------------------------------------------------- battery ----
battery() {
    local log="$OUT/h1253_battery.$REV.log" rc passed
    note "== (c) full battery flagless (test-backend-ops test -b GAUDI0) $(stamp)"
    ./test-backend-ops test -b GAUDI0 > "$log" 2>&1
    rc=$?
    passed=$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)
    note "  battery rc=$rc [$passed] backends=$(grep -aoE '[0-9]+/[0-9]+ backends passed' "$log" | tail -1)"
    attest "$log" || exit 1; fault_gate "$log"
    if [ "$rc" -eq 0 ] && [ -n "$passed" ] && ! grep -aq 'Failing tests:' "$log"; then
        note "  battery GREEN"
    else note "  !! battery NOT green"; grep -aA12 'Failing tests:' "$log" | head -14 | sed 's/^/   /' | tee -a "$LOG"; exit 1; fi
}

# ------------------------------------------------------------------ guard ----
# The stored flagless references the guard compares the proof arms against (the
# card's /mnt/run_logs carries the earlier rounds' logs). A missing one is
# named and the guard reports NOT MEASURED -- never a pass (h1262 trap).
ref_log() { ls -1 "$OUT"/$1 2>/dev/null | head -1; }

guard_proof() {
    local g="$PWD/h1253_tools/decode_guard.sh" rc b1b b27 t1r t27r
    [ -f "$g" ] || { note "  !! h1253_tools/decode_guard.sh not found -- guard NOT MEASURED (copy it with the census tooling)"; exit 2; }
    b1b="$(ref_log 'h1250_flagless_bench1b.*.log')"
    b27="$(ref_log 'h1249_base_27b.*.log')"
    t1r="$(ref_log 'h1249_text_default.*.log')"
    t27r="$(ref_log 'h1237_i4_cli_def.*.log')"
    note "== (i) decode_guard: census + tg64 (mode equal) + text, ONE exit code $(stamp)"
    note "  refs: 1B bench=${b1b:-MISSING} 27B bench=${b27:-MISSING} 1B text=${t1r:-MISSING} 27B text=${t27r:-MISSING}"
    bash "$g" --logs "$OUT" --mode equal \
        --trace "h1253_c1b_stderr.$REV.log" \
        --trace "h1253_c27b_stderr.$REV.log" \
        --bench "${b1b:-MISSING_1b_bench.log},h1253_bench_1b.$REV.log" \
        --bench "${b27:-MISSING_27b_bench.log},h1253_bench_27b.$REV.log" \
        --cli "${t1r:-MISSING_1b_text.log},h1253_text1b.$REV.log" \
        --cli "${t27r:-MISSING_27b_text.log},h1253_c27b_text.$REV.log" \
        2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    note "  guard rc=$rc (0 PASS / 1 FAIL / 2 NOT MEASURED / 3 ORIGINAL body launched)"
    exit "$rc"
}

lut_gate
knob_view
case "$PART" in
    mdfree)  mdfree ;;
    census)  census1b; census27b ;;
    bench)   bench 1b "$M1"; bench 27b "$M27" ;;
    knobs)   knobs ;;
    battery) battery ;;
    guard)   guard_proof ;;
esac
note "[h1253_probe $PART] done"
