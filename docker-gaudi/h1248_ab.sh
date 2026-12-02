#!/bin/bash
# h1248 item 2 -- the 27B reproduction at the tip: pass 1, ONE llama-cli run per arm,
# <= 2 loads per container (card; plans/h1248-claimed-unaries-determinism-handover.md
# item 2). Runs INSIDE the device container, cwd /mnt/build_gaudi (run_device.sh's
# `-- ./h1248_ab.sh REV <part>` form).
#
# The invocation is the h1188/h1190 one VERBATIM (the cell D that produced the stored
# reference sha): llama-cli -m 27B -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 -kvo
# --temp 0 -st, env GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1
# GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1. `-kvo` is llama-cli's device-KV
# form (the plan's `-nkvo 0` is llama-bench's spelling; `-nkvo 1` on llama-cli makes
# "1" a positional arg, and the host-KV cell faulted the device under L10 at h1189).
#
# Arms (env deltas on cell D; the three claim sub-knobs are env_off -- only the literal
# "0" is off -- so every sub-knob an arm does not set is env -u'd, never assumed):
#   ref      cell D                                     the reference arm
#   extra    + CLAIM_EXTRA=1
#   ss       + CLAIM_EXTRA=1 CLAIM_SOFTPLUS=0           SILU + SIGMOID
#   sp       + CLAIM_EXTRA=1 CLAIM_SIGMOID=0            SILU + SOFTPLUS
#   pp       + CLAIM_EXTRA=1 CLAIM_SILU=0               SIGMOID + SOFTPLUS
#   nobatch  + CLAIM_EXTRA=1 GGML_GAUDI_BATCH=0         the M1 bisect arm
#   silu     + CLAIM_EXTRA=1 CLAIM_SIGMOID=0 CLAIM_SOFTPLUS=0    pass 2: the singles
#   sigmoid  + CLAIM_EXTRA=1 CLAIM_SILU=0 CLAIM_SOFTPLUS=0
#   softplus + CLAIM_EXTRA=1 CLAIM_SILU=0 CLAIM_SIGMOID=0
#   gdn      + GGML_GAUDI_GDN_BLOCK=1 (no EXTRA)        pass 2: the second seam
#
# Pass 1 containers (the plan's 6 loads / 3 containers, <= 2 per container):
#   A = ref extra        B = ss sp        C = pp nobatch
# Pass 2 (one repeat per off-ref arm, plus the singles and gdn): pass the SAME arm
# twice in ONE container, e.g. `h1248_ab.sh REV extra extra`, `REV ss ss`, `REV silu
# sigmoid`, `REV softplus gdn` -- the table's Reproduced column then reads YES / no.
#
# Definitions (pre-registered by the plan):
#   Reproduced      := the outputs of TWO RUNS OF ONE ARM differ. Pass 1 is one run
#                      per arm, so Reproduced reads "not tested" there by construction.
#   reference moved := the ref arm's sha differs from the stored 5329eb6234e42966 --
#                      its own row, recorded, NEVER a reproduction.
#
# Two shas per run, both recorded and printed:
#   text_sha   sha256[:16] of the GENERATED TEXT under the validated filter (the h1234
#              ship recipe's clean(): ANSI CSI stripped, [gaudi-...] chatter removed
#              incl. mid-line, control bytes dropped; the body = the lines strictly
#              between the prompt echo and the `[ Prompt:` perf line, blank-trimmed --
#              filter_cli.py + cli_text_diff.py's extract(), verbatim regexes). This
#              is chatter-immune: the instrument for "Reproduced" and "vs reference".
#   h1190_sha  the h1188/h1190 pipeline verbatim (stdout from the prompt echo to the
#              end, minus `^[ Prompt` lines, CRs dropped, ANSI stripped). The ONLY sha
#              comparable with the stored reference and the memory's per-arm shas --
#              and only under the SAME prompt, which is why PROMPT defaults to the
#              h1188/h1190 prompt "Once upon a time there was a machine that could"
#              and NOT to llama-cli's default (the plan says "default prompt"; the
#              stored sha was not taken with it, so a default-prompt ref arm would
#              read "reference moved" for a reason that is not the numerics).
#
# Usage:   bash h1248_ab.sh REV A|B|C          the pass-1 containers
#          bash h1248_ab.sh REV <arm>[,<arm>]  explicit arms, max 2 per container
#          H1248_PROMPT="<text>"               override the prompt (recorded per run)
# Exit: 0 = every arm produced attested, non-empty text; 1 = a fault or an empty run.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1248ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV_WANT="${1:-}"
[ -n "$REV_WANT" ] || { echo "usage: h1248_ab.sh REV A|B|C | REV <arm>[,<arm>]   (build_rev.txt must start with REV)" >&2; exit 1; }
case "$REV_WANT" in *[!0-9a-fA-F]*|'') echo "h1248ab: REV must be a hex prefix (got '$REV_WANT')" >&2; exit 1 ;; esac
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$REV_WANT"*) ;;
    *) echo "h1248ab: build_rev.txt is '$REV', not a '$REV_WANT' prefix -- refuse" >&2; exit 1 ;;
esac
PART="${2:-}"
[ -n "$PART" ] || { echo "usage: h1248_ab.sh REV A|B|C | REV <arm>[,<arm>]" >&2; exit 1; }
case "$PART" in
    A) ARMS="ref extra" ;;
    B) ARMS="ss sp" ;;
    C) ARMS="pp nobatch" ;;
    *) ARMS="$(printf '%s' "$PART" | tr ',' ' ')" ;;
esac
# shellcheck disable=SC2086
set -- $ARMS
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "h1248ab: 1 or 2 arms per container (got: $ARMS) -- the 14 GB host wedges on a third 27B load" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "h1248ab: python3 missing in the container (the text filter) -- refusing before any load" >&2; exit 2; }

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1248_ab_summary.$REV.log"
CID="$(hostname 2>/dev/null || echo container)"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="${H1248_PROMPT:-Once upon a time there was a machine that could}"
STORED_REF=5329eb6234e42966          # h1188/h1190, cell D, this prompt, the h1190 pipeline
# the memory's per-arm shas at 0bbb53e1b (h1190/h1192), same pipeline; 8-char forms are prefixes
stored_for() { # <arm> -> the recorded sha set, or empty
    case "$1" in
        ref)      echo "$STORED_REF" ;;
        extra)    echo "3e6dffb0 a1d37cbd dc2f3f1c 16ae4c08" ;;
        ss)       echo "e317f8fe 899e2ed6" ;;
        silu)     echo "b9b2f7f502141027" ;;
        sigmoid)  echo "b9b2f7f502141027" ;;
        softplus) echo "f7d0ccb4e74ca20f" ;;
        *)        echo "" ;;
    esac
}
arm_env() { # <arm> -> the env delta on cell D (space-separated VAR=VAL), rc 1 when unknown
    case "$1" in
        ref)      echo "" ;;
        extra)    echo "GGML_GAUDI_CLAIM_EXTRA=1" ;;
        ss)       echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SOFTPLUS=0" ;;
        sp)       echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SIGMOID=0" ;;
        pp)       echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0" ;;
        nobatch)  echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_BATCH=0" ;;
        silu)     echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0" ;;
        sigmoid)  echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SOFTPLUS=0" ;;
        softplus) echo "GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0" ;;
        gdn)      echo "GGML_GAUDI_GDN_BLOCK=1" ;;
        *)        return 1 ;;
    esac
}
for a in "$@"; do arm_env "$a" >/dev/null || { echo "h1248ab: unknown arm '$a' (ref|extra|ss|sp|pp|nobatch|silu|sigmoid|softplus|gdn)" >&2; exit 1; }; done

CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed|spills to VLM|no usable device|segmentation|PAGE_FAULT|PMMU|ggml_abort'
PROMPT_RE="$(printf '%s' "$PROMPT" | sed 's/[][\.*^$\/]/\\&/g')"
PROMPT_SHA="$(printf '%s' "$PROMPT" | sha256sum | cut -c1-12)"
fail=0
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
lut_gate() {
    [ -f /mnt/build_gaudi/kernels/ggml_unary_silu_gaudi2.o ] && [ -f /mnt/build_gaudi/kernels/ggml_unary_sigmoid_gaudi2.o ] \
        && [ -f /mnt/build_gaudi/kernels/ggml_unary_softplus_gaudi2.o ] \
        || { echo "  !! a claimed-unary ELF is missing from kernels/ -- refusing" >&2; exit 1; }
    [ -f /mnt/build_gaudi/kernels/tpc_func_lut.bin ] && [ -f /mnt/build_gaudi/kernels/tpc_func_lut32.bin ] \
        || { echo "  !! LUT arena incomplete -- refusing a model load (h525)" >&2; exit 1; }
}
attest() { # <out> <err>
    cat "$1" "$2" 2>/dev/null | grep -aq '\[gaudi-device\] hlthunk launcher: card' || { echo "  !! NO ATTESTATION ($1)" >&2; return 1; }
    cat "$1" "$2" 2>/dev/null | grep -aq '\[gaudi-device\] MOCK launcher' && { echo "  !! MOCK ($1)" >&2; return 1; }
    cat "$1" "$2" 2>/dev/null | grep -am1 '\[gaudi-device\] hlthunk launcher: card' | sed 's/^/  ATTEST /'
    return 0
}
fault_gate() { # <out> <err>
    if cat "$1" "$2" 2>/dev/null | grep -aqE "$FAULT_RE"; then
        echo "  !! FAULT in $1/$2 -- the lane STOPS here:" >&2
        cat "$1" "$2" 2>/dev/null | grep -aEm3 "$FAULT_RE" >&2; exit 1
    fi
    return 0
}
sha1190() { # <out> -- the h1188/h1190 pipeline verbatim
    tr -d '\r' < "$1" | sed -E 's/\x1b\[[0-9;]*m//g' | sed -n "/^> ${PROMPT_RE}\$/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16
}
text_sha() { # <out> -> "<sha16> <chars>"; the validated filter + extract, verbatim regexes
    python3 -I - "$1" "$PROMPT" <<'PY'
import hashlib, re, sys
path, prompt = sys.argv[1], sys.argv[2]
s = open(path, encoding="utf-8", errors="replace").read()
# build_check/h1237/i4_census/filter_cli.py clean()
s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
s = re.sub(r"\[gaudi-[^\n]*\n?", "", s)  # cache/timing lines, incl. mid-line
s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", s)
# docker-gaudi/tools/cli_text_diff.py extract()
lines = s.splitlines()
start = next((i for i, l in enumerate(lines) if l.strip() == "> " + prompt), None)
if start is None:
    start = next((i for i, l in enumerate(lines) if l.strip().endswith(prompt)), None)
end = None
if start is not None:
    end = next((i for i, l in enumerate(lines) if i > start and l.lstrip().startswith("[ Prompt:")), None)
body = [l.rstrip() for l in lines[start + 1:end]] if (start is not None and end is not None) else []
while body and not body[0]:
    body.pop(0)
while body and not body[-1]:
    body.pop()
t = "\n".join(body)
print(f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:16]} {len(t)}")
PY
}

cli_arm() { # <arm> -- ONE 27B load
    local arm=$1 xenv log out err rc pre ts tsha hsha chars nrun f
    xenv="$(arm_env "$arm")"
    f="$OUT/h1248_ab_${arm}.$REV.txt"; nrun=$(( $( [ -f "$f" ] && wc -l < "$f" || echo 0 ) + 1 ))
    log="$OUT/h1248_ab_cli_${arm}.r${nrun}.$REV.log"; out="${log%.log}.out"; err="${log%.log}.err"
    if wait_clean 24; then pre=$(load1); else pre=$(load1); note "  (host not quiet after 120 s: load $pre -- loading anyway, recorded)"; fi
    ts=$(date +%s)
    note "== cli $arm run=$nrun pre load=$pre  $(stamp)"
    note "  env: $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 (every unset claim sub-knob -u'd)"
    # the h1190 invocation verbatim; stdout and stderr kept apart (the h1190 sha reads stdout)
    env -u GGML_GAUDI_CLAIM_EXTRA -u GGML_GAUDI_CLAIM_SILU -u GGML_GAUDI_CLAIM_SIGMOID -u GGML_GAUDI_CLAIM_SOFTPLUS \
        -u GGML_GAUDI_GDN_BLOCK -u GGML_GAUDI_BATCH \
        $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 -kvo --temp 0 -st \
        > "$out" 2> "$err" < /dev/null
    rc=$?
    note "  cli $arm run=$nrun rc=$rc  $(stamp)  out=$(wc -c < "$out") B"
    attest "$out" "$err" || { fail=1; return 1; }
    fault_gate "$out" "$err"
    [ "$(wc -c < "$out")" -ge 10 ] || { note "  !! $arm run=$nrun: stdout is empty -- a load/launch error, not a result"; head -20 "$err" | sed 's/^/    /' | tee -a "$LOG"; fail=1; return 1; }
    grep -aE 'eval time|prompt eval time|tokens per second' "$err" | tail -4 | sed 's/^/  PERF /' | tee -a "$LOG"
    grep -aiE 'not supported|cannot run|ggml_abort|abort|stale|corrupt' "$err" | head -3 | sed 's/^/  REFUSE /' | tee -a "$LOG"
    read -r tsha chars <<< "$(text_sha "$out")"
    hsha=$(sha1190 "$out")
    if [ -z "$chars" ] || [ "$chars" -eq 0 ]; then
        note "  !! $arm run=$nrun: EMPTY generation (text chars=0) -- refusing to hash it (sha256(\"\") is a constant)"; fail=1; return 1
    fi
    echo "run=$nrun arm=$arm text_sha=$tsha chars=$chars h1190_sha=$hsha rc=$rc container=$CID started=$ts prompt_sha=$PROMPT_SHA env=[$xenv]" >> "$f"
    note "  SHA $arm run=$nrun text_sha=$tsha chars=$chars h1190_sha=$hsha (stored ref $STORED_REF)"
    note "  LOGF $out / $err"
    return 0
}

field() { sed -n "s/.* $2=\([^ ]*\).*/\1/p" <<< "$1" | head -1; }

print_table() { # every result file of this REV (this container's and earlier ones')
    local arms="ref extra ss sp pp nobatch silu sigmoid softplus gdn" arm f n last t h ch distinct ref_t ref_h ref_p vs_ref vs_stored repro stored hit
    ref_t=""; ref_h=""; ref_p=""
    f="$OUT/h1248_ab_ref.$REV.txt"
    if [ -f "$f" ]; then last=$(tail -1 "$f"); ref_t=$(field "$last" text_sha); ref_h=$(field "$last" h1190_sha); ref_p=$(field "$last" prompt_sha); fi
    note "== h1248_ab pass table rev=$REV container=$CID prompt_sha=$PROMPT_SHA (prompt: \"$PROMPT\") =="
    note "definitions: Reproduced := two runs of ONE arm differ (text_sha); reference moved := the ref arm's h1190_sha != $STORED_REF (its own row, never a reproduction)"
    note "arm       | text_sha          | h1190_sha         | chars | runs | vs reference (text_sha)   | vs stored reference (h1190_sha)       | Reproduced"
    for arm in $arms; do
        f="$OUT/h1248_ab_${arm}.$REV.txt"; [ -f "$f" ] || continue
        n=$(wc -l < "$f"); last=$(tail -1 "$f")
        t=$(field "$last" text_sha); h=$(field "$last" h1190_sha); ch=$(field "$last" chars); ref_p_last=$(field "$last" prompt_sha)
        distinct=$(awk '{for(i=1;i<=NF;i++) if ($i ~ /^text_sha=/) print substr($i,10)}' "$f" | sort -u | wc -l)
        if [ "$arm" = ref ]; then
            vs_ref="REFERENCE"
            if [ "$h" = "$STORED_REF" ]; then vs_stored="same ($STORED_REF)"
            else vs_stored="REFERENCE MOVED (stored $STORED_REF)"; fi
        else
            if [ -z "$ref_t" ]; then vs_ref="ref=NA (not run yet)"
            elif [ "$ref_p" != "$ref_p_last" ]; then vs_ref="ref=NA (different prompt)"
            elif [ "$t" = "$ref_t" ]; then vs_ref="same"
            else vs_ref="DIFFER"; fi
            stored="$(stored_for "$arm")"; hit=""
            for s in $stored; do case "$h" in "$s"*) hit="$s" ;; esac; done
            if [ -z "$stored" ]; then vs_stored="(none recorded)"
            elif [ -n "$hit" ]; then vs_stored="matches recorded $hit"
            else vs_stored="differs from recorded [$stored]"; fi
        fi
        if [ "$n" -lt 2 ]; then repro="not tested ($n run)"
        elif [ "$distinct" -eq 1 ]; then repro="no ($n runs, same text)"
        else repro="YES ($n runs, $distinct distinct texts)"; fi
        printf '%-10s| %-17s | %-17s | %5s | %4d | %-26s | %-37s | %s\n' "$arm" "$t" "$h" "$ch" "$n" "$vs_ref" "$vs_stored" "$repro" | tee -a "$LOG"
    done
    note "(text_sha = the filtered generated text, filter_cli.py + cli_text_diff.py regexes; h1190_sha = the h1188/h1190 stdout pipeline, the one comparable with the stored shas)"
    note "(offline cross-check on the dev box: python -I build_check/h1237/i4_census/filter_cli.py <out> <out.filtered>; python -I docker-gaudi/tools/cli_text_diff.py <a.filtered> <b.filtered> --prompt \"\$PROMPT\")"
}

lut_gate
note "== h1248_ab rev=$REV container=$CID part=$PART arms=[$*] =="
for a in "$@"; do cli_arm "$a" || { print_table; note "[h1248_ab $PART] done WITH FAILURES (fail=$fail)"; exit 1; }; done
print_table
[ "$fail" -eq 0 ] && note "[h1248_ab $PART] done, every arm attested and non-empty" || { note "[h1248_ab $PART] done WITH FAILURES (fail=$fail)"; exit 1; }
