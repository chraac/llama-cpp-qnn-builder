#!/bin/bash
# h1216 STEP 2 -- same-binary GEMV_SP ON vs OFF A/B on the 27B decode (-nkvo).
#
# The arm GGML_GAUDI_GEMV_SP selects a softplus x scale fused GEMV epilogue in
# the delta-net gate. The shipped binary (build_rev 21fab865e4) defaults it OFF;
# GGML_GAUDI_GEMV_SP=1 turns it on at runtime, so BOTH arms run the SAME binary.
#
# Text uses the canonical h1088/h1187 harness (prompt "Once upon a time ...",
# -c 512 -n 64 --ignore-eos --temp 0 -st, -nkvo = the shipped serving default);
# the shipped-cell reference sha is b9b2f7f502141027. Order = ON first, OFF
# second, so the (possibly warm-cache) second run is the baseline -> a SHIP is
# not flattered by a warm second arm.
#
# NOTE: GEMV_SP only fires on n_tok == 1 (gemv_bias_shape requires it), so
# PREFILL is provably byte-identical between arms -- pp is not measured.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1216: not inside the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=b9b2f7f502141027

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1216"; mkdir -p "$OUT" 2>/dev/null || OUT=/tmp/h1216; mkdir -p "$OUT"
LOG="$OUT/h1216_ab.$REV.log"; : > "$LOG" 2>/dev/null || true
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|Segmentation fault|segmentation fault|ggml_abort|assert|PAGE_FAULT|out of memory|Cannot allocate'
FAIL=0
say(){ echo "$@" | tee -a "$LOG"; }
strip(){ sed -E 's/\x1b\[[0-9;]*m//g'; }
stamp(){ date '+%H:%M:%S'; }
load1(){ awk '{print $1}' /proc/loadavg; }

attest(){ [ -f "$1" ] || return 1; grep -aq 'hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

gen_sha(){ # text sha over the canonical region (no trace lines present)
    tr -d '\r' < "$1" | strip | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16
}
gen_bytes(){ tr -d '\r' < "$1" | strip | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | wc -c; }
tg_of(){ grep -aE 'Generation:' "$1" | tail -1 | strip | sed -E 's/.*Generation: *([0-9.]+).*/\1/'; }
pp_of(){ grep -aE 'Prompt:' "$1" | tail -1 | strip | sed -E 's/.*Prompt: *([0-9.]+).*/\1/'; }

do_arm(){ # do_arm <tag> <gemv_sp_value>
    local tag="$1" val="$2"
    local L="$OUT/ab_${tag}.$REV.log"
    say "----- ARM $tag GEMV_SP='$val' START load=$(load1) $(stamp) -----"
    timeout 3600 env GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_GEMV_SP="$val" \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -st > "$L" 2>&1 < /dev/null
    local rc=$?
    say "----- ARM $tag END rc=$rc load=$(load1) $(stamp) -----"
    attest "$L" || { say "  !! [$tag] no hlthunk attestation / MOCK"; FAIL=1; }
    grep -aiE "$FAULT_RE" "$L" 2>/dev/null | head -3 | sed "s/^/  SIG[$tag] /" | tee -a "$LOG"
    local ntrace; ntrace=$(grep -acE '^\[gaudi-(op|d6|pass)' "$L" 2>/dev/null || true)
    [ "${ntrace:-0}" != 0 ] && say "  !! [$tag] $ntrace trace lines leak into the text region (sha unreliable)"
    local sha bytes tg pp
    sha=$(gen_sha "$L"); bytes=$(gen_bytes "$L"); tg=$(tg_of "$L"); pp=$(pp_of "$L")
    say "  [$tag] sha=$sha bytes=$bytes  prompt=${pp:-?} t/s  generation=${tg:-?} t/s"
    echo "$sha" > "$OUT/ab_${tag}.sha"
    printf '%s %s %s\n' "$tag" "$sha" "$tg" > "$OUT/ab_${tag}.row"
    say "  [$tag] text head:"; tr -d '\r' < "$L" | strip | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | head -4 | sed "s/^/    | /" | tee -a "$LOG"
}

say "== h1216 A/B same-binary GEMV_SP ON vs OFF rev=$REV host=$(hostname) nproc=$(nproc) $(stamp) =="
say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)  load1m=$(load1)"
say "  reference shipped-cell sha (OFF, h1187) = $REF"

do_arm on  1     # ON first (cold) -> conservative if warm cache favours the 2nd run
say "  [gap] load=$(load1) $(stamp)"
do_arm off 0

say "----- RESULT (rev=$REV) -----"
local_on=$(cat "$OUT/ab_on.sha" 2>/dev/null); local_off=$(cat "$OUT/ab_off.sha" 2>/dev/null)
ton=$(cat "$OUT/ab_on.row" 2>/dev/null | awk '{print $3}'); toff=$(cat "$OUT/ab_off.row" 2>/dev/null | awk '{print $3}')
say "  ON  sha=$local_on  generation=${ton:-?} t/s"
say "  OFF sha=$local_off  generation=${toff:-?} t/s"
say "  OFF-vs-reference: $local_off vs $REF -> $([ "$local_off" = "$REF" ] && echo MATCH || echo DIFF)"
say "  ON-vs-OFF text:   $([ -n "$local_on" ] && [ "$local_on" = "$local_off" ] && echo IDENTICAL || echo CHANGED)"
awk -v a="${ton:-0}" -v b="${toff:-0}" 'BEGIN{ if (b+0>0) printf "  generation delta: ON %.3f vs OFF %.3f = %+.2f%%\n", a, b, (a/b-1)*100; else print "  generation delta: n/a" }' | tee -a "$LOG"

say "== end FAIL=$FAIL $(stamp) =="
exit "$FAIL"
