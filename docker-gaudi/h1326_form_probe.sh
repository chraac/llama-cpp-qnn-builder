#!/bin/bash
# h1326 -- launch-form arms under the scal pass (which prefetch is load-bearing):
# the form-separating f16 case, the whole suite, the text gate and the untraced
# token benches. Build-free; run INSIDE the device container. ONE arm per
# invocation.
#
# Run it from <builder> through the card transport. run_device.sh does NOT ship
# scripts out of docker-gaudi/, so copy this file into the build tree first
# (the build tree is mounted at /mnt/build_gaudi inside the container):
#   cp docker-gaudi/h1326_form_probe.sh build_gaudi/ && \
#       chmod +x build_gaudi/h1326_form_probe.sh
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- \
#       env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels timeout 900 \
#       ./h1326_form_probe.sh device
#   ... ./h1326_form_probe.sh sep vendor_wait       (timeout 600)
#   ... ./h1326_form_probe.sh suite vendor_wait     (timeout 1200)
#   ... ./h1326_form_probe.sh text1b S              (timeout 600)
#   ... ./h1326_form_probe.sh text27b PF vendor_wait  (timeout 900)
#   ... ./h1326_form_probe.sh bench1b S             (timeout 900)
#   ... ./h1326_form_probe.sh bench27b PF vendor_wait (timeout 1800)
# --build-dir is resolved relative to docker-gaudi/: the release tree is
# ../build_gaudi. A profiling tree is ../build_gaudi_prof.
#
# Subcommands and arms (every write under $RUN_LOG_PATH/gaudi/h1326/, default
# /mnt/run_logs/gaudi/h1326/):
#   device                 first contact on the RELEASE tree, no form: the h1325
#                          device recipe -- one 1B pass load (llama-bench
#                          -p 0 -n 32 -r 1 -v), both engagement lines, the CSV
#                          row kinds (profiling build only; see below) and the
#                          LUT gate. 1 model load.
#   sep <form>             the form-separating f16 MUL_MAT case under the pass:
#                            ./test-backend-ops test -b GAUDI0 -o MUL_MAT \
#                                -p 'type_a=f16,type_b=f32,m=16,n=1,k=256'
#                          (the h1317 Item 32 / h1320 Item 3b command, taken
#                          from the fetched env_X=... log names). 0 model loads.
#   suite <form>           ./test-backend-ops test -b GAUDI0 under the pass
#                          (1237/1237). 0 model loads.
#   suiteq                 the same suite under the pass + GGML_GAUDI_SCAL_PASS_QUEUE=2
#                          (h1331: the depth-2 launch queue, per-launch bracket
#                          forced, no explicit form). 0 model loads.
#   text1b <S|PF> [form]   ./llama-cli -m <1B> -c 512 -p France -n 64 -ngl 99
#   text27b <S|PF> [form]  --temp 0 -st -kvo   (no -v: the text gates run
#                          untraced; the explicit form's engagement line is an
#                          unconditional fprintf and lands before the prompt
#                          echo, so it is still in the log). 1 model load each.
#   text1b M_TEXT | text27b M_TEXT   (h1331) the SAME text gate under the scal
#                          pass with GGML_GAUDI_SCAL_PASS_ROUNDING=merge and the
#                          pass's default form (no explicit form). 1 model load.
#   text1b Q_TEXT | text27b Q_TEXT   (h1331) the SAME text gate under the scal
#                          pass + GGML_GAUDI_SCAL_PASS_QUEUE=2 (the depth-2 launch
#                          queue, per-launch bracket forced, no explicit form). 1
#                          model load.
#   bench1b  <S|P|PM|PF|P24|PQ> [form]   ONE untraced process:
#   bench27b <S|P|PM|PF|P24|PQ> [form]   ./llama-bench -p 512 -n 16,64,256 -r 3 \
#                                      -ngl 99 -lm dio
#                          S shipped; P pass; PM pass +
#                          GGML_GAUDI_SCAL_PASS_ROUNDING=merge (h1331);
#                          PF pass+form; P24 pass +
#                          GGML_GAUDI_DECODE_PARTS=24 (h1326 Item 2); PQ pass +
#                          GGML_GAUDI_SCAL_PASS_QUEUE=2 (h1331, the depth-2 queue).
#                          1 model load each. P vs PM is the product carrier's
#                          split-vs-merge A/B; P vs PQ is the queue A/B.
#   prof <27b|1b> <S|P|PI>   (h1331) MODEL-LEVEL PROFILING of the product carrier:
#                          ./llama-bench -m <model> -p 0 -n 64 -r 1 -ngl 99 -lm dio -v
#                          ONE process, decode only, one CSV per arm. S shipped;
#                          P the scalar pass route (all four scal knobs); PI the
#                          same pass under the vendor_init launch form (h1326
#                          Item 1), so the profile can be taken under the form
#                          the lane is measuring. The
#                          prepared-pass cache is pinned ON (the product default;
#                          an unset GGML_GAUDI_PASS_CACHE is OFF in the source) and
#                          the launch queue is OFF -- the production carrier.
#                          Always sets GGML_GAUDI_OP_TRACE=1 (the batch carrier's
#                          CSV rows are all `batch`, so per-op attribution needs
#                          the launcher's own per-launch trace), GGML_GAUDI_PROFILE
#                          and GGML_GAUDI_LAUNCH_TIMING=1. THIS ARM IS THE TRACED
#                          ONE: unlike text/bench it requires the per-pass
#                          `[gaudi-scal-pass] pass=` line on P (gated by
#                          GGML_GAUDI_SCAL_PASS_TRACE, which it also sets).
#                          `-v` is REQUIRED: without it llama-bench installs a null
#                          ggml log callback (tools/llama-bench/llama-bench.cpp),
#                          which drops every GGML_LOG_INFO/ERROR line -- the
#                          per-pass trace, the per-launch OP_TRACE lines and a
#                          `submit refused` alike. It REFUSES to run on a release
#                          tree (no CSV is possible there); build with
#                          -DGGML_GAUDI_PROFILING=on, e.g. --build-dir
#                          ../build_gaudi_prof. 1 model load each.
#
# The form is ALWAYS the third positional on a text/bench PF arm ("PF" means
# pass + form and the value cannot be guessed): <form> is required on sep,
# suite and on PF, and forbidden on every other arm. Accepted values:
#   vendor        the Synapse form that is the pass default (h1317 Item 36)
#   vendor_wait   prefetch before the WAIT/SIGNAL programs only (Item 0a)
#   vendor_op     prefetch before the OP programs only          (Item 0b)
#   vendor_init   the hoist, once per engine per pass (Item 1; built at dev
#                 c87d50e50c, list cache keyed by layout at 3fabdea047). A program
#                 without the prefix is never first on its engine: the per-engine
#                 set is cleared at the first op of a pass, the scal list cache
#                 stays active with the per-chunk prefix layout in its key (a
#                 replayed prepared pass restores the stored layout), and the
#                 opt-in build-skip cache is off while the form is active. Reset
#                 risk as for the other forms.
#
# Routes. SHIPPED = GGML_GAUDI_SCAL_PASS=0, the explicit opt-out: since h1332
# (2026-12-10) the scal pass is the backend's DEFAULT route and an arm with none
# of the four scal knobs runs the PASS, not the shipped route. PASS = GGML_GAUDI_SCAL_OPERANDS=1
# GGML_GAUDI_SCAL_PASS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor.
# The list cache stays at its default (32 MiB; this driver never sets it). A
# form is set ONLY on a PASS arm, and a form arm always carries all four route
# knobs (asserted before the process starts).
#
# Card-safety rules this driver enforces itself:
#   * GGML_GAUDI_TPC_LAUNCH_FORM=default is refused on every arm (it reset the
#     card twice).
#   * an inherited GGML_GAUDI_TPC_LAUNCH_FORM (any non-empty value) is refused:
#     the driver sets the form explicitly, per arm.
#   * any inherited GGML_GAUDI_TPC_CMD* is refused.
#   * the driver never sets a form on a SHIPPED arm.
#   * GGML_GAUDI_PASS_CACHE at entry must be unset or 1 (the compose file
#     resolves it to 1; anything else would silently change every arm).
#
# Gates (any failure STOPs at once: a STOPPED line and a non-zero exit; no
# retry, no next arm):
#   every arm       rc=0; a card attestation; no MOCK launcher; no hard-fault
#                   string; no "submit refused"; no "mailbox host wait missed";
#                   a non-empty log.
#   device          `launch form vendor_init (scal pass default` once; the
#                   `[gaudi-scal-cache] scal list cache: on` line; the
#                   `--- chunks:` line; a tg32 row; NO explicit-form line; no
#                   per-pass `[gaudi-scal-pass] pass=` line (trace stays off).
#                   A profiling build (>= 1 GGML_GAUDI_PERF_LOGGER string in
#                   libggml-gaudi.so) additionally needs a non-empty CSV with
#                   op/pass/graph/sync rows and, for the 1B, graph>=2 + gap>=1.
#                   The RELEASE tree cannot write a CSV (GGML_GAUDI_PROFILING is
#                   OFF by default, ggml/src/ggml-gaudi/CMakeLists.txt:191), so
#                   on release the CSV gate is SKIPPED and the skip is printed.
#                   This is the plan's "first contact on the release tree"
#                   versus the h1325 CSV recipe: they cannot both hold.
#   sep             the reset signature is checked FIRST: rc=137 or any of
#                   PMMU0_PAGE_FAULT_WR_PERM / "page fault on va 0x0" /
#                   tpc_hbw_rresp_err / DCORE0_TPC0_AXI_ERR_RSP / "Going to
#                   reset device" -> print the matched lines and exit 4.
#                   Otherwise: exactly one (GGML_GAUDI_TPC_LAUNCH_FORM) line
#                   naming the form; NO `scal pass default` line; `2/2 tests
#                   passed`; a `Backend GAUDI:` line carrying OK. exit 0 safe,
#                   exit 3 any other failure.
#   suite           the same engagement gate; `1237/1237 tests passed`; a
#                   `Backend GAUDI:` OK line.
#   text            S: no explicit-form line, no scal-pass-default line. PF:
#                   exactly one explicit line naming the form, no default line.
#                   M_TEXT (h1331): the scal-pass-default line once, no explicit
#                   form line, and the [gaudi-knobs] census carries
#                   GGML_GAUDI_SCAL_PASS_ROUNDING=merge (the merge knob arrived).
#                   The generated span (cli_text_diff.py's definition) must be
#                   >= 40 bytes; its sha256 is printed. The span is the lines
#                   strictly between the `> France` echo and the `[ Prompt:`
#                   line, with ANSI/chatter/control bytes stripped.
#   bench           pp512, tg16, tg64, tg256 rows. S: no form/default line.
#                   P/PM/P24: the scal-pass-default line once and the
#                   `scal list cache FINAL:` census. PF: the explicit form line
#                   once, no default line. P24 also needs
#                   `GGML_GAUDI_DECODE_PARTS=24` in the [gaudi-knobs] census
#                   (the source prints no resolved-parts line -- see below).
#                   PM (h1331) also needs GGML_GAUDI_SCAL_PASS_ROUNDING=merge in
#                   that census, and every arm must have no `submit refused`
#                   line.
#   prof            rc=0; a non-empty log; no MOCK launcher, no hard-fault string,
#                   no `submit refused`; a non-empty CSV with at least one row of
#                   each of op/pass/graph/sync; an `L10 pass cache FINAL:` line
#                   with hits > 0 (the prepared-pass cache is engaged on BOTH
#                   routes); NO `launch queue depth 2 engaged` line (this arm is
#                   queue-off by definition). P also needs the scal-pass-default
#                   engagement line and the per-pass `[gaudi-scal-pass] pass=`
#                   trace line (this is the traced arm); S must carry neither an
#                   explicit-form nor a scal-pass-default line.
#
# P24 and the resolved parts. gaudi-launch-hlthunk.cpp:1208 is a COMMENT; :1210
# reads GGML_GAUDI_DECODE_PARTS; there is no print of the resolved `parts`
# value anywhere. The only line naming the knob is the [gaudi-knobs] census
# (`GGML_GAUDI_DECODE_PARTS=24`), which is unconditional, so P24 gates on that.
# `[gaudi-desc] hdr ... parts=%u` (line 1148) prints the descriptor's
# parts_hint, not the resolved value, and is INFO (absent on an untraced bench);
# it is printed when present but never gated.
#
# bench logs carry the UTC stamp (bench27b_PF_<UTC>.log): invocations are run
# interleaved (four processes per arm), so <arm>.log would collide. The text
# arms include the form in the log name for the same reason.
#
# Test seam: H1326_TREE, H1326_M1, H1326_M27, H1326_OUT.
set -u

PFX=h1326
TREE="${H1326_TREE:-/mnt/build_gaudi}"
M1="${H1326_M1:-$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf}"
M27="${H1326_M27:-$TREE/models/Qwen3.8-27B-q4.gguf}"
PROFILE_ARGS='-p 0 -n 32 -r 1 -ngl 99 -lm dio -v'
BENCH_ARGS='-p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio'
PROF_BENCH_ARGS='-p 0 -n 64 -r 1 -ngl 99 -lm dio -v'
TEXT_ARGS='-c 512 -p France -n 64 -ngl 99 --temp 0 -st -kvo'
SEP_FILTER='type_a=f16,type_b=f32,m=16,n=1,k=256'
SUITE_WANT='1237/1237 tests passed'
TEXT_PROMPT='France'
TEXT_MIN=40
FORM_LIST='vendor vendor_wait vendor_op vendor_init'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no usable device|device reset|Going to reset device|PMMU0_PAGE_FAULT_WR_PERM|page fault on va 0x0|DCORE0_TPC0_AXI_ERR_RSP|Killing user process|exceeds LUT cache|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|Segmentation fault|Aborted \(core'
RESET_RE='PMMU0_PAGE_FAULT_WR_PERM|page fault on va 0x0|tpc_hbw_rresp_err|DCORE0_TPC0_AXI_ERR_RSP|Going to reset device'

TREE_ABS=''
OUT=''
REV=''
PROF=0
STAMP=''
N=0
R_KIND=''
R_MODEL=''
R_ROUTE=''
R_FORM=''
R_DECODE24=0
R_MERGE=0   # h1331: M_TEXT / PM — GGML_GAUDI_SCAL_PASS_ROUNDING=merge
R_QUEUE=0   # h1331: Q_TEXT / PQ / suiteq — GGML_GAUDI_SCAL_PASS_QUEUE=2
DISP=''

usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "forms:  $FORM_LIST   (vendor_init: built; its list-cache key carries the prefix layout)"
    echo "usage:"
    echo "  $0 device"
    echo "  $0 sep <form> | suite <form> | suiteq"
    echo "  $0 text1b <S|P|PF|M_TEXT|Q_TEXT> [form] | text27b <S|P|PF|M_TEXT|Q_TEXT> [form]"
    echo "  $0 bench1b <S|P|PM|PF|P24|PQ> [form] | bench27b <S|P|PM|PF|P24|PQ> [form]"
    echo "  $0 prof <27b|1b> <S|P|PI>"
    echo "  (ONE arm per invocation)"
}

die() { echo "$PFX: $*" >&2; exit 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
last_line() { grep -a -F -- "$2" "$1" 2>/dev/null | tail -1; }
say() { echo "$@"; }
# fixed-string / regex counts that are 0 on a missing file (never empty)
count_of() { local n; n=$(grep -a -F -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }
countE_of() { local n; n=$(grep -a -E -c -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }

# A non-empty scal route knob is an attempt to route through the pass. The
# compose file forwards these as EMPTY strings when the host leaves them unset,
# so presence alone is not "set" -- only a non-empty value is.
scal_knob_nonempty() {
    local k v
    for k in GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_COPY GGML_GAUDI_SCAL_PASS_ROUTE; do
        v="${!k:-}"
        if [ -n "$v" ]; then echo "$k=$v"; return 0; fi
    done
    return 1
}

# The value is accepted only on a pass arm; default is never accepted.
validate_form() {   # <form>
    case "$1" in
        ''|default)
            die "GGML_GAUDI_TPC_LAUNCH_FORM=$1 is never allowed (\"default\" reset the card twice)"
            ;;
        vendor|vendor_wait|vendor_op|vendor_init)
            ;;
        *)
            die "unknown form '$1' (accepted: $FORM_LIST)"
            ;;
    esac
}

lut_gate() {   # <tree>
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    return 0
}

init_tree() {
    [ -d "$TREE" ] || die "no such tree: $TREE"
    TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
    cd "$TREE_ABS" || exit 1
    [ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
    REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
    [ -n "$REV" ] || REV=unknown
    if [ -n "${H1326_OUT:-}" ]; then
        OUT="$H1326_OUT"
    elif [ -n "${RUN_LOG_PATH:-}" ]; then
        OUT="$RUN_LOG_PATH/gaudi/h1326"
    else
        OUT="/mnt/run_logs/gaudi/h1326"
    fi
    mkdir -p "$OUT" || die "cannot create $OUT"
    OUT="$(cd "$OUT" && pwd -P)" || die "cannot resolve $OUT"
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    # the tree's own libraries FIRST (never another tree's)
    export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-/usr/local/lib}"
    BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1
              GGML_GAUDI_LAUNCH=hlthunk)
    # Unset every inherited GGML_GAUDI_* EXCEPT PASS_CACHE (the product default)
    # and FAULT_TRACE (h1331: a diagnostic the caller turns on from outside, so
    # an arm can be run with the backend's fault reporter armed; default off, it
    # changes no arm's recipe) and SCAL_PASS_TIMING (h1331: the pass's own host
    # cost line, `[scal-pass-timing]`; the same kind of caller-side diagnostic,
    # so any arm can be run with it without a new arm name) and
    # SCAL_PASS_BARRIERS (h1331: the per-launch ALLOC_BARRIER_V2 +
    # DISPATCH_BARRIER pair that the depth-2 queue forces on every program; the
    # source accepts none/dispatch/launch, so passing it from outside prices the
    # bracket at depth 1 without a new arm name) and MAILBOX_HOST (h1331: with it
    # "0" a pass loses its closer wait and signal chunks and retires through the
    # copy-read word wait instead, on BOTH routes -- the per-pass protocol
    # ablation, priced here where a pass is hundreds of microseconds long). All
    # four are default off / default on; no arm's recipe changes.
    UNSET_ARGS=()
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        case "$_k" in
            GGML_GAUDI_PASS_CACHE|GGML_GAUDI_FAULT_TRACE|GGML_GAUDI_SCAL_PASS_TIMING) continue ;;
            GGML_GAUDI_SCAL_PASS_BARRIERS|GGML_GAUDI_MAILBOX_HOST) continue ;;
        esac
        UNSET_ARGS+=(-u "$_k")
    done
    UNSET_ARGS+=(-u GAUDI_SUBMIT)
    # A profiling build carries GGML_GAUDI_PERF_LOGGER strings; a release does
    # not (CMakeLists.txt:191). Only the CSV gate depends on it.
    PROF=$(count_of ./libggml-gaudi.so 'GGML_GAUDI_PERF_LOGGER')
    [ "$PROF" -ge 1 ] && PROF=1 || PROF=0
}

merge_env() {   # <extra...> -> RUN_ENV (BASE_ENV minus overridden keys, then extras)
    local kv k e skip
    RUN_ENV=()
    for kv in "${BASE_ENV[@]}"; do
        k=${kv%%=*}; skip=0
        for e in "$@"; do
            [ "${e%%=*}" = "$k" ] && skip=1
        done
        [ "$skip" -eq 0 ] && RUN_ENV+=("$kv")
    done
    for e in "$@"; do RUN_ENV+=("$e"); done
}

has_backend_ok() {   # <log> -- the OK is ANSI-coloured, so match the line loosely
    grep -a -F 'Backend GAUDI:' "$1" 2>/dev/null | grep -a -q -F 'OK'
}

# Count explicit engagement lines that name this form. A plain -F for "vendor"
# would also hit "vendor_wait"/"vendor_op", so require a token boundary.
explicit_form_lines() {   # <log> <form>
    grep -a -F '(GGML_GAUDI_TPC_LAUNCH_FORM)' "$1" 2>/dev/null \
        | grep -a -E -c "(^|[^A-Za-z0-9_])$2([^A-Za-z0-9_]|$)" | tr -d ' '
}

# The generated text span, exactly as docker-gaudi/tools/cli_text_diff.py
# defines it: strip ANSI CSI; strip any [gaudi-...]/[h<digits>...] chatter from
# the tag to the end of its line AND the newline (so a mid-line chatter joins
# the next line, as the Python regex's "\n?" does); remove control bytes; find
# the first line that strips to "> <prompt>", then the first later line whose
# lstrip starts with "[ Prompt:"; take the lines between, rstrip them, drop
# leading/trailing blank lines and join with "\n".
text_span() {   # <log> -> prints the span; exit 1 if an anchor is missing
    awk -v prompt="$TEXT_PROMPT" '
        BEGIN { esc=sprintf("%c",27); ctl=sprintf("[%c%c%c]",13,12,11); started=0; ended=0; n=0; join=0; buf="" }
        {
            s=$0
            gsub(esc "\\[[0-9;]*[A-Za-z]", "", s)                 # ANSI CSI
            if (match(s, /\[(gaudi-|h[0-9]+)/)) {                # chatter to EOL
                s=substr(s,1,RSTART-1); j=1
            } else j=0
            gsub(ctl, "", s)                                     # CR / FF / VT (Python CTRL)
            if (join) { buf=buf s } else { buf=s }
            join=j
            if (j) next
            line=buf
            if (!started) {
                t=line; gsub(/^[ \t]+/,"",t); gsub(/[ \t]+$/,"",t)
                if (t == "> " prompt) started=1
            } else if (!ended) {
                t=line; sub(/^[ \t]+/,"",t)
                if (substr(t,1,9) == "[ Prompt:") ended=1
                else body[n++]=line
            }
        }
        END {
            if (!started || !ended) exit 1
            for (i=0;i<n;i++) { b=body[i]; sub(/[ \t]+$/,"",b); body[i]=b }
            a=0; c=n-1
            while (a<=c && body[a]=="") a++
            while (c>=a && body[c]=="") c--
            out=""; first=1
            for (i=a;i<=c;i++) { if (first) { out=body[i]; first=0 } else out=out "\n" body[i] }
            printf "%s", out
        }' "$1"
}

run_arm() {
    N=$((N + 1))
    local akey
    case "$R_KIND" in
        device) akey=device ;;
        sep|suite) akey="${R_KIND}_${R_FORM}"; [ "$R_KIND" = suite ] && [ -z "$R_FORM" ] && akey=suiteq ;;
        text|bench)
            akey="${CMD}_${ARM}"
            [ -n "$R_FORM" ] && akey="${akey}_${R_FORM}"
            ;;
        prof) akey="prof_${ARM}_${FORM}" ;;
        *) die "internal: no kind" ;;
    esac
    local log
    case "$R_KIND" in
        bench) log="$OUT/${akey}_${STAMP}.log" ;;
        *)     log="$OUT/${akey}.log" ;;
    esac
    local csv="$OUT/${akey}_prof.csv"
    local -a RARGV=()
    case "$R_KIND" in
        device)          RARGV=(-m "$R_MODEL" $PROFILE_ARGS) ;;
        sep)             RARGV=(test -b GAUDI0 -o MUL_MAT -p "$SEP_FILTER") ;;
        suite)           RARGV=(test -b GAUDI0) ;;
        text)            RARGV=(-m "$R_MODEL" $TEXT_ARGS) ;;
        bench)           RARGV=(-m "$R_MODEL" $BENCH_ARGS) ;;
        prof)            RARGV=(-m "$R_MODEL" $PROF_BENCH_ARGS) ;;
        *) die "internal: no args" ;;
    esac
    local bin
    case "$R_KIND" in
        device|bench|prof) bin=./llama-bench ;;
        sep|suite)    bin=./test-backend-ops ;;
        text)         bin=./llama-cli ;;
    esac
    if [ -n "$R_MODEL" ]; then
        [ -f "$R_MODEL" ] || { say "  !! model missing: $R_MODEL"; say "[$PFX $DISP] STOPPED"; exit 1; }
    fi
    [ -x "$bin" ] || { say "  !! $TREE_ABS/$bin missing or not executable"; say "[$PFX $DISP] STOPPED"; exit 1; }

    # A profiling arm on a release tree is a silent no-op (GGML_GAUDI_PROFILE
    # does not exist there), so it would write no CSV at all. Refuse before
    # touching any artifact instead of "passing" with an empty/missing CSV.
    if [ "$R_KIND" = prof ] && [ "$PROF" -eq 0 ]; then
        say "  !! prof arm needs the PROFILING tree: this is a release build (no GGML_GAUDI_PERF_LOGGER in libggml-gaudi.so), where GGML_GAUDI_PROFILE is a no-op and no CSV can be written"
        say "  !! build one with -DGGML_GAUDI_PROFILING=on (e.g. --build-dir ../build_gaudi_prof) and point H1326_TREE at it; refusing to run"
        say "[$PFX $DISP] STOPPED"
        exit 1
    fi

    rm -f "$log" "$csv"

    local -a EXTRA=()
    if [ "$R_ROUTE" = PASS ]; then
        EXTRA+=(GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_PASS=1
                GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_PASS_ROUTE=vendor)
    fi
    if [ "$R_ROUTE" = SHIPPED ]; then
        # h1332: the scal pass is the backend's DEFAULT route since 2026-12-10
        # (GGML_GAUDI_SCAL_PASS unset/empty = ON). The shipped arm is the explicit
        # opt-out; without this line an S arm would silently measure the pass.
        EXTRA+=(GGML_GAUDI_SCAL_PASS=0)
    fi
    if [ -n "$R_FORM" ]; then
        EXTRA+=(GGML_GAUDI_TPC_LAUNCH_FORM="$R_FORM")
    fi
    if [ "$R_DECODE24" -eq 1 ]; then
        EXTRA+=(GGML_GAUDI_DECODE_PARTS=24)
    fi
    if [ "$R_MERGE" -eq 1 ]; then
        # h1331: M_TEXT / PM — the same gate with the segment-wise merge rounding.
        EXTRA+=(GGML_GAUDI_SCAL_PASS_ROUNDING=merge)
    fi
    if [ "$R_QUEUE" -eq 1 ]; then
        # h1331: Q_TEXT / PQ / suiteq — the depth-2 launch queue (the source
        # forces the per-launch barrier bracket on every program). L10 is pinned
        # ON here (the production carrier's compose default) because the arm's
        # gate proves the prepared-pass cache ran under the queue; this touches
        # no other arm.
        EXTRA+=(GGML_GAUDI_SCAL_PASS_QUEUE=2 GGML_GAUDI_PASS_CACHE=1)
    fi
    if [ "$R_KIND" = device ] && [ "$PROF" -eq 1 ]; then
        EXTRA+=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1)
    fi
    if [ "$R_KIND" = prof ]; then
        # h1331: model-level profiling of the product carrier. The prepared-pass
        # cache is pinned ON: unset is OFF in the source
        # (gaudi-launch-hlthunk.cpp:3777), and this arm's gate proves it engaged
        # on both routes. The launch queue is OFF (nothing sets the queue knob).
        # OP_TRACE names every launch in the log -- the batch carrier's own CSV
        # rows are all `batch`, so per-op attribution needs it. PROFILE writes the
        # CSV; LAUNCH_TIMING prints the `[gaudi-timing]` L10 FINAL census.
        # SCAL_PASS_TRACE is the knob that actually gates the per-pass
        # `[gaudi-scal-pass] pass=` line the P gate reads (h1322 lever A;
        # gaudi-scal-pass-knobs.h:214) -- OP_TRACE is a DIFFERENT line. Both are
        # GGML_LOG_INFO, which is why PROF_BENCH_ARGS carries -v: without it
        # llama-bench nulls the ggml log callback and neither line is written.
        EXTRA+=(GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_SCAL_PASS_TRACE=1
                GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_LAUNCH_TIMING=1)
    fi
    merge_env ${EXTRA[@]+"${EXTRA[@]}"}

    # A form arm must carry the whole pass route -- refuse before the card.
    if [ -n "$R_FORM" ]; then
        local k
        for k in GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_COPY GGML_GAUDI_SCAL_PASS_ROUTE; do
            printf '%s\n' "${RUN_ENV[@]}" | grep -q "^$k=." || die "internal: form arm '$R_FORM' without $k"
        done
    fi

    # The route is chosen by the arm, not the harness: report anything dropped.
    if [ "$R_ROUTE" = SHIPPED ]; then
        local hit
        if hit=$(scal_knob_nonempty); then
            say "  NOTE inherited scal route knob dropped (this arm is SHIPPED): $hit"
        fi
    fi

    say ""
    say "== arm $akey ($N): model=$([ -n "$R_MODEL" ] && basename "$R_MODEL" || echo none) route=$R_ROUTE form=${R_FORM:-none} kind=$R_KIND timestamp=$STAMP =="
    say "  CMD: $bin ${RARGV[*]}"
    say "  ENV: ${RUN_ENV[*]}"
    env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        "$bin" "${RARGV[@]}" < /dev/null > "$log" 2>&1
    local rc=$?
    [ -f "$log" ] || : > "$log"

    local att mock fault ref mis pl eng_def eng_tag cache_on cache_final build rnd qdep eng_q
    local l10_line l10_hits l10_rate list_line list_hits list_rate
    att=ok;  grep -aq 'hlthunk launcher: card' "$log" || att=NO_ATTEST
    mock=$(count_of "$log" 'MOCK launcher')
    fault=$(countE_of "$log" "$HARD_RE")
    ref=$(count_of "$log" 'submit refused')
    mis=$(count_of "$log" 'mailbox host wait missed')
    pl=$(count_of "$log" '[gaudi-scal-pass] pass=')
    eng_def=$(count_of "$log" 'scal pass default')
    eng_tag=$(count_of "$log" '(GGML_GAUDI_TPC_LAUNCH_FORM)')
    cache_on=$(count_of "$log" '[gaudi-scal-cache] scal list cache: on')
    cache_final=$(count_of "$log" '[gaudi-scal-cache] scal list cache FINAL')
    # h1331: the merge knob's arrival, from the unconditional [gaudi-knobs] census.
    rnd=$(count_of "$log" 'GGML_GAUDI_SCAL_PASS_ROUNDING=merge')
    # h1331: the depth-2 launch queue's arrival (census) and engagement line.
    qdep=$(count_of "$log" 'GGML_GAUDI_SCAL_PASS_QUEUE=2')
    eng_q=$(count_of "$log" 'launch queue depth 2')
    # L10 under the queue: the atexit FINAL line proves the prepared-pass cache
    # ran, and its hit count proves it replayed (not merely that it missed).
    # Format: "[gaudi-timing] --- L10 pass cache FINAL: N hits, M misses (P % hit), ..."
    l10_line=$(last_line "$log" 'L10 pass cache FINAL')
    l10_hits=$(printf '%s' "$l10_line" | sed -n 's/.*FINAL: \([0-9][0-9]*\) hits.*/\1/p')
    l10_rate=$(printf '%s' "$l10_line" | sed -n 's/.*(\([0-9][0-9.]*\) % hit).*/\1/p')
    l10_hits=${l10_hits:-0}
    # The scal list cache's FINAL line, for the summary only (no gate here): its
    # hit rate tracks L10's, because a rebuilt pass only hits while its chunk
    # addresses (cb_va, part of the key) are stable. See the report.
    list_line=$(last_line "$log" 'scal list cache FINAL')
    list_hits=$(printf '%s' "$list_line" | sed -n 's/.*FINAL: \([0-9][0-9]*\) hits.*/\1/p')
    list_rate=$(printf '%s' "$list_line" | sed -n 's/.*(\([0-9][0-9.]*\) % hit).*/\1/p')
    list_hits=${list_hits:-0}
    build="$(grep -a -m1 -E '(^| )build: ' "$log" 2>/dev/null | sed 's/.*build: //')"
    local explicit_n=0
    [ -n "$R_FORM" ] && { explicit_n=$(explicit_form_lines "$log" "$R_FORM") || true; }

    say "  RUN rc=$rc log=$(basename "$log")"
    say "  BUILD ${build:-NONE}"
    say "  ATTEST $(last_line "$log" 'hlthunk launcher: card')"
    say "  PASS_CACHE_ENV ${GGML_GAUDI_PASS_CACHE:-<unset>} PROFILE_BUILD=$([ "$PROF" -eq 1 ] && echo profiling || echo release)"
    say "  SCAN mock=$mock fault=$fault explicit=$explicit_n eng_tag=$eng_tag eng_default=$eng_def cache_on=$cache_on cache_final=$cache_final passlines=$pl refused=$ref missed=$mis rounding=$rnd qdepth=$qdep eng_queue=$eng_q l10=${l10_hits}/${l10_rate:-?}% list=${list_hits}/${list_rate:-?}%"

    local reset_hits='' reset_n=0
    reset_hits=$(grep -a -i -E -- "$RESET_RE" "$log" 2>/dev/null || true)
    reset_n=$(printf '%s' "$reset_hits" | grep -c . 2>/dev/null || true)
    reset_n=${reset_n:-0}

    local bad=0

    # ---- the reset signature is the decisive verdict on the sep arm ----------
    if [ "$rc" -eq 137 ] || [ "$reset_n" -gt 0 ]; then
        say "  RESET SIGNATURE (rc=$rc matches=$reset_n):"
        printf '%s\n' "$reset_hits" | sed 's/^/    /'
        say "ARM $akey rev=$REV rc=$rc att=$att RESULT=reset"
        say "[$PFX $DISP] STOPPED"
        if [ "$R_KIND" = sep ]; then return 4; fi
        return 3
    fi

    # ---- common gates --------------------------------------------------------
    [ "$rc" -eq 0 ]  || { say "  !! rc=$rc"; bad=1; }
    [ "$att" = ok ]  || { say "  !! attestation=$att"; bad=1; }
    [ "$mock" -eq 0 ] || { say "  !! MOCK launcher lines=$mock"; bad=1; }
    [ "$fault" -eq 0 ] || { say "  !! hard-fault strings=$fault"; bad=1; }
    [ "$ref" -eq 0 ]  || { say "  !! submit refused=$ref"; bad=1; }
    [ "$mis" -eq 0 ]  || { say "  !! mailbox host wait missed=$mis"; bad=1; }
    [ -s "$log" ]     || { say "  !! log empty"; bad=1; }
    # The per-pass trace must stay OFF on every existing arm. The prof kind is the
    # traced one: its P arms require the line (gated below), its S arms do not.
    if [ "$R_KIND" != prof ]; then
        [ "$pl" -eq 0 ] || { say "  !! per-pass [gaudi-scal-pass] pass= line present ($pl); trace must stay off"; bad=1; }
    fi

    # ---- per-kind gates ------------------------------------------------------
    case "$R_KIND" in
        device)
            [ "$eng_def" -ge 1 ] || { say "  !! missing 'launch form vendor_init (scal pass default' line"; bad=1; }
            [ "$eng_tag" -eq 0 ] || { say "  !! device carries an explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line ($eng_tag)"; bad=1; }
            [ "$cache_on" -ge 1 ] || { say "  !! missing '[gaudi-scal-cache] scal list cache: on' line"; bad=1; }
            # The `--- chunks:` census prints only under GGML_GAUDI_LAUNCH_TIMING,
            # which this driver sets on profiling arms only -- so it exists on a
            # profiling build and never on the release tree. There the proof that
            # the batch carrier RAN is the unconditional L10 census line.
            if [ "$PROF" -eq 1 ]; then
                grep -aq -- '--- chunks:' "$log" || { say "  !! no chunks: line"; bad=1; }
            else
                grep -aq -- 'L10 census:' "$log" || { say "  !! no 'L10 census:' line (release build: the carrier's proof)"; bad=1; }
                say "  CHUNKS_GATE=skipped (release build: '--- chunks:' prints only under GGML_GAUDI_LAUNCH_TIMING); L10 census used: $(last_line "$log" 'L10 census:' | cut -c1-110)"
            fi
            grep -aq ' tg32 ' "$log" || { say "  !! no tg32 bench row"; bad=1; }
            if [ "$PROF" -eq 1 ]; then
                [ -s "$csv" ] || { say "  !! CSV empty/missing"; bad=1; }
                local k c have_op=0 have_stage=0 have_pass=0 have_graph=0 have_gap=0 have_sync=0
                local kindlist=''
                if [ -f "$csv" ]; then
                    for k in op stage pass graph gap sync copy api token; do
                        c=$(grep -a -c "^$k," "$csv" 2>/dev/null); c=${c:-0}
                        kindlist="$kindlist $k=$c"
                        case "$k" in
                            op) have_op=$c ;; stage) have_stage=$c ;; pass) have_pass=$c ;;
                            graph) have_graph=$c ;; gap) have_gap=$c ;; sync) have_sync=$c ;;
                        esac
                    done
                fi
                say "  CSV${kindlist} file=$(basename "$csv")"
                { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ] \
                    && [ "$have_sync" -ge 1 ]; } || \
                    { say "  !! CSV missing op/pass/graph/sync rows (op=$have_op pass=$have_pass graph=$have_graph sync=$have_sync)"; bad=1; }
                { [ "$have_graph" -ge 2 ] && [ "$have_gap" -ge 1 ]; } || \
                    { say "  !! 1B CSV missing token-boundary rows (graph=$have_graph gap=$have_gap; want graph>=2, gap>=1)"; bad=1; }
            else
                say "  CSV_GATE=skipped (release build: GGML_GAUDI_PROFILE is a no-op; no CSV can exist)"
            fi
            ;;
        sep)
            [ "$explicit_n" -eq 1 ] || { say "  !! explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line naming '$R_FORM' count=$explicit_n (want exactly 1)"; bad=1; }
            [ "$eng_def" -eq 0 ] || { say "  !! sep carries the scal-pass-default line ($eng_def)"; bad=1; }
            grep -aq -F '2/2 tests passed' "$log" || { say "  !! missing '2/2 tests passed'"; bad=1; }
            has_backend_ok "$log" || { say "  !! missing a 'Backend GAUDI: ... OK' line"; bad=1; }
            say "  SEP $(grep -a -F 'tests passed' "$log" | tail -1 | sed 's/^ *//')"
            ;;
        suite)
            if [ -n "$R_FORM" ]; then
                [ "$explicit_n" -eq 1 ] || { say "  !! explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line naming '$R_FORM' count=$explicit_n (want exactly 1)"; bad=1; }
                [ "$eng_def" -eq 0 ] || { say "  !! suite carries the scal-pass-default line ($eng_def)"; bad=1; }
            else
                # h1331 suiteq: the pass with its default form + the queue knob.
                [ "$eng_def" -ge 1 ] || { say "  !! suiteq missing 'launch form vendor_init (scal pass default' line"; bad=1; }
                [ "$eng_tag" -eq 0 ] || { say "  !! suiteq carries an explicit form line ($eng_tag)"; bad=1; }
            fi
            grep -aq -F "$SUITE_WANT" "$log" || { say "  !! missing '$SUITE_WANT'"; bad=1; }
            has_backend_ok "$log" || { say "  !! missing a 'Backend GAUDI: ... OK' line"; bad=1; }
            say "  SUITE $(grep -a -F 'tests passed' "$log" | tail -1 | sed 's/^ *//')"
            ;;
        text)
            if [ "$R_ROUTE" = PASS ]; then
                if [ -n "$R_FORM" ]; then
                    [ "$explicit_n" -eq 1 ] || { say "  !! explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line naming '$R_FORM' count=$explicit_n (want exactly 1)"; bad=1; }
                    [ "$eng_def" -eq 0 ] || { say "  !! PF carries the scal-pass-default line ($eng_def)"; bad=1; }
                else
                    # h1331 M_TEXT: the pass with its default form and the merge rounding.
                    [ "$eng_def" -ge 1 ] || { say "  !! M_TEXT missing 'launch form vendor_init (scal pass default' line"; bad=1; }
                    [ "$eng_tag" -eq 0 ] || { say "  !! M_TEXT carries an explicit form line ($eng_tag)"; bad=1; }
                fi
            else
                [ "$eng_tag" -eq 0 ] || { say "  !! S carries an explicit form line ($eng_tag)"; bad=1; }
                [ "$eng_def" -eq 0 ] || { say "  !! S carries the scal-pass-default line ($eng_def)"; bad=1; }
            fi
            local span sha nbytes
            if span=$(text_span "$log"); then
                nbytes=$(printf '%s' "$span" | wc -c | tr -d ' ')
                sha=$(printf '%s' "$span" | sha256sum | awk '{print $1}')
                say "  TEXT sha256=$sha bytes=$nbytes prompt=$TEXT_PROMPT span=between_\"> $TEXT_PROMPT\"_and_\"[ Prompt:\""
                [ "${nbytes:-0}" -ge "$TEXT_MIN" ] || { say "  !! generated span too short ($nbytes < $TEXT_MIN bytes)"; bad=1; }
            else
                say "  !! generated-text span not found (prompt echo or '[ Prompt:' line missing)"; bad=1
            fi
            ;;
        bench)
            if [ "$R_ROUTE" = PASS ]; then
                if [ -n "$R_FORM" ]; then
                    [ "$explicit_n" -eq 1 ] || { say "  !! explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line naming '$R_FORM' count=$explicit_n (want exactly 1)"; bad=1; }
                    [ "$eng_def" -eq 0 ] || { say "  !! PF carries the scal-pass-default line ($eng_def)"; bad=1; }
                else
                    [ "$eng_def" -ge 1 ] || { say "  !! missing 'launch form vendor_init (scal pass default' line"; bad=1; }
                    [ "$eng_tag" -eq 0 ] || { say "  !! P/PM/P24 carries an explicit form line ($eng_tag)"; bad=1; }
                fi
                # h1326 Item 1: vendor_init keeps the scal list cache ACTIVE (the
                # key carries the per-chunk prefix layout), so its census is
                # expected here as for every other form.
                [ "$cache_final" -ge 1 ] || { say "  !! missing '[gaudi-scal-cache] scal list cache FINAL:' census"; bad=1; }
            else
                [ "$eng_tag" -eq 0 ] || { say "  !! S carries an explicit form line ($eng_tag)"; bad=1; }
                [ "$eng_def" -eq 0 ] || { say "  !! S carries the scal-pass-default line ($eng_def)"; bad=1; }
            fi
            grep -aq ' pp512 ' "$log" || { say "  !! no pp512 bench row"; bad=1; }
            grep -aq ' tg16 '  "$log" || { say "  !! no tg16 bench row"; bad=1; }
            grep -aq ' tg64 '  "$log" || { say "  !! no tg64 bench row"; bad=1; }
            grep -aq ' tg256 ' "$log" || { say "  !! no tg256 bench row"; bad=1; }
            say "  PP512 $(grep -a ' pp512 ' "$log" | tail -1 | sed 's/^ *//')"
            say "  TG16  $(grep -a ' tg16 '  "$log" | tail -1 | sed 's/^ *//')"
            say "  TG64  $(grep -a ' tg64 '  "$log" | tail -1 | sed 's/^ *//')"
            say "  TG256 $(grep -a ' tg256 ' "$log" | tail -1 | sed 's/^ *//')"
            if [ "$R_DECODE24" -eq 1 ]; then
                local line=''
                [ "$(count_of "$log" 'GGML_GAUDI_DECODE_PARTS=24')" -ge 1 ] || { say "  !! [gaudi-knobs] census does not carry GGML_GAUDI_DECODE_PARTS=24"; bad=1; }
                line=$(grep -a -o -E 'GGML_GAUDI_DECODE_PARTS=[^ ]+' "$log" | tail -1)
                say "  KNOB_PARTS ${line:-NONE}"
                line=$(grep -a -E 'parts=[0-9]+' "$log" | tail -1)
                say "  RESOLVED_PARTS ${line:+$line}"
                [ -n "$line" ] || say "  RESOLVED_PARTS NONE (the source prints no resolved-parts line; see the header)"
            fi
            ;;
        prof)
            if [ "$R_ROUTE" = PASS ]; then
                if [ -n "$R_FORM" ]; then
                    # PI: the pass under an explicit launch form (vendor_init).
                    [ "${explicit_n:-0}" -eq 1 ] || { say "  !! explicit (GGML_GAUDI_TPC_LAUNCH_FORM) line naming '$R_FORM' count=${explicit_n:-0} (want exactly 1)"; bad=1; }
                    [ "$eng_def" -eq 0 ] || { say "  !! prof PI carries the scal-pass-default line ($eng_def)"; bad=1; }
                else
                    # The product carrier's engagement: the pass with its default form.
                    [ "$eng_def" -ge 1 ] || { say "  !! missing 'launch form vendor_init (scal pass default' line"; bad=1; }
                    [ "$eng_tag" -eq 0 ] || { say "  !! prof P carries an explicit form line ($eng_tag)"; bad=1; }
                fi
                # This arm is the traced one (OP_TRACE=1): the per-pass line the
                # text/bench arms must NOT see is REQUIRED here.
                [ "$pl" -ge 1 ] || { say "  !! missing per-pass [gaudi-scal-pass] pass= line (this prof arm is traced)"; bad=1; }
            else
                [ "$eng_def" -eq 0 ] || { say "  !! prof S carries the scal-pass-default line ($eng_def)"; bad=1; }
                [ "$eng_tag" -eq 0 ] || { say "  !! prof S carries an explicit form line ($eng_tag)"; bad=1; }
            fi
            # The prepared-pass cache is the product configuration on BOTH routes
            # (it is the batch carrier's mechanism, not the scal pass's).
            [ -n "$l10_line" ] || { say "  !! missing '[gaudi-timing] --- L10 pass cache FINAL:' line (the prepared-pass cache did not run)"; bad=1; }
            [ "${l10_hits:-0}" -gt 0 ] || { say "  !! L10 pass cache FINAL has $l10_hits hits (want > 0: the prepared-pass cache must be engaged)"; bad=1; }
            say "  L10 hits=${l10_hits:-0} hit_rate=${l10_rate:-?}%"
            # Queue-off by definition: this arm profiles the production carrier.
            local qeng
            qeng=$(count_of "$log" 'launch queue depth 2 engaged')
            [ "$qeng" -eq 0 ] || { say "  !! 'launch queue depth 2 engaged' line present ($qeng); this prof arm is queue-off by definition"; bad=1; }
            # The profiler's CSV: one row of each kind the launcher emits.
            [ -s "$csv" ] || { say "  !! CSV empty/missing"; bad=1; }
            local kk cc have_op=0 have_stage=0 have_pass=0 have_graph=0 have_gap=0 have_sync=0
            local kindlist=''
            if [ -f "$csv" ]; then
                for kk in op stage pass graph gap sync copy api token; do
                    cc=$(grep -a -c "^$kk," "$csv" 2>/dev/null); cc=${cc:-0}
                    kindlist="$kindlist $kk=$cc"
                    case "$kk" in
                        op) have_op=$cc ;; stage) have_stage=$cc ;; pass) have_pass=$cc ;;
                        graph) have_graph=$cc ;; gap) have_gap=$cc ;; sync) have_sync=$cc ;;
                    esac
                done
            fi
            say "  CSV${kindlist} file=$(basename "$csv")"
            { [ "$have_op" -ge 1 ] && [ "$have_pass" -ge 1 ] && [ "$have_graph" -ge 1 ] \
                && [ "$have_sync" -ge 1 ]; } || \
                { say "  !! CSV missing op/pass/graph/sync rows (op=$have_op pass=$have_pass graph=$have_graph sync=$have_sync)"; bad=1; }
            ;;
    esac

    # h1331: the merge rounding must arrive on the arms that set it (M_TEXT, PM)
    # and on no other arm. The [gaudi-knobs] census is an unconditional fprintf.
    if [ "$R_MERGE" -eq 1 ]; then
        [ "$rnd" -ge 1 ] || { say "  !! [gaudi-knobs] census does not carry GGML_GAUDI_SCAL_PASS_ROUNDING=merge (the merge knob did not arrive)"; bad=1; }
    else
        [ "$rnd" -eq 0 ] || { say "  !! [gaudi-knobs] carries GGML_GAUDI_SCAL_PASS_ROUNDING=merge on an arm that does not set it ($rnd)"; bad=1; }
    fi

    # h1331: the depth-2 queue knob must arrive (census) and engage (the one
    # launcher line) on Q_TEXT / PQ / suiteq, and on no other arm.
    if [ "$R_QUEUE" -eq 1 ]; then
        [ "$qdep" -ge 1 ] || { say "  !! [gaudi-knobs] census does not carry GGML_GAUDI_SCAL_PASS_QUEUE=2 (the queue knob did not arrive)"; bad=1; }
        [ "$eng_q" -ge 1 ] || { say "  !! missing the 'launch queue depth 2' engagement line"; bad=1; }
        # L10 must be ON under the queue (the slot-keyed key makes them coexist):
        # the FINAL census line is present and it replayed at least one pass.
        [ -n "$l10_line" ] || { say "  !! missing '[gaudi-timing] --- L10 pass cache FINAL:' line under the queue (L10 did not run)"; bad=1; }
        [ "${l10_hits:-0}" -gt 0 ] || { say "  !! L10 pass cache FINAL under the queue has $l10_hits hits (want > 0: L10 must be engaged)"; bad=1; }
        say "  L10_UNDER_QUEUE hits=${l10_hits:-0} hit_rate=${l10_rate:-?}%"
    else
        [ "$qdep" -eq 0 ] || { say "  !! [gaudi-knobs] carries GGML_GAUDI_SCAL_PASS_QUEUE=2 on an arm that does not set it ($qdep)"; bad=1; }
        [ "$eng_q" -eq 0 ] || { say "  !! 'launch queue depth 2' engagement line on an arm that does not set the knob ($eng_q)"; bad=1; }
    fi

    if [ "$bad" -ne 0 ]; then
        say "ARM $akey rev=$REV rc=$rc att=$att fault=$fault RESULT=fault"
        say "[$PFX $DISP] STOPPED"
        return 3
    fi
    say "ARM $akey rev=$REV rc=$rc att=ok fault=0 l10_hits=${l10_hits:-0} l10_rate=${l10_rate:-?}% RESULT=ok"
    return 0
}

# ---------------------------------------------------------------------------
CMD="${1:-}"
ARM="${2:-}"
FORM="${3:-}"
case "$CMD" in
    device|sep|suite|suiteq|text1b|text27b|bench1b|bench27b|prof) ;;
    ''|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

case "$CMD" in
    device)
        [ -z "$ARM" ] || die "device takes no arm"
        [ -z "$FORM" ] || die "device takes no form"
        ;;
    sep|suite)
        [ -n "$ARM" ] || { echo "$PFX: $CMD needs a form" >&2; usage; exit 2; }
        [ -z "$FORM" ] || die "$CMD takes exactly one form argument"
        validate_form "$ARM"
        FORM="$ARM"
        ;;
    suiteq)
        [ -z "$ARM" ] || die "suiteq takes no form (it runs the pass with the queue knob)"
        [ -z "$FORM" ] || die "suiteq takes no form"
        ;;
    text1b|text27b)
        [ -n "$ARM" ] || { echo "$PFX: $CMD needs S, PF, M_TEXT or Q_TEXT" >&2; usage; exit 2; }
        case "$ARM" in
            S|P|PF|M_TEXT|Q_TEXT) ;;
            *) die "$CMD: arm must be S, P, PF, M_TEXT or Q_TEXT (got '$ARM')" ;;
        esac
        if [ "$ARM" = PF ]; then
            [ -n "$FORM" ] || die "$CMD PF needs a form (PF = pass + form; e.g. '$CMD PF vendor_wait')"
            validate_form "$FORM"
        elif [ "$ARM" = M_TEXT ]; then
            [ -z "$FORM" ] || die "$CMD M_TEXT takes no form (it runs the pass's default form with the merge rounding)"
        elif [ "$ARM" = Q_TEXT ]; then
            [ -z "$FORM" ] || die "$CMD Q_TEXT takes no form (it runs the pass's default form with the queue knob)"
        else
            [ -z "$FORM" ] || die "$CMD S takes no form"
        fi
        ;;
    bench1b|bench27b)
        [ -n "$ARM" ] || { echo "$PFX: $CMD needs S, P, PM, PF, P24 or PQ" >&2; usage; exit 2; }
        case "$ARM" in
            S|P|PM|P24|PQ)
                [ -z "$FORM" ] || die "$CMD $ARM takes no form"
                ;;
            PF)
                [ -n "$FORM" ] || die "$CMD PF needs a form (PF = pass + form; e.g. '$CMD PF vendor_wait')"
                validate_form "$FORM"
                ;;
            *) die "$CMD: arm must be S, P, PM, PF, P24 or PQ (got '$ARM')" ;;
        esac
        ;;
    prof)
        [ -n "$ARM" ] || { echo "$PFX: prof needs a model: 27b or 1b" >&2; usage; exit 2; }
        case "$ARM" in
            27b|1b) ;;
            *) die "prof: model must be 27b or 1b (got '$ARM')" ;;
        esac
        [ -n "$FORM" ] || { echo "$PFX: prof needs a route: S, P or PI" >&2; usage; exit 2; }
        case "$FORM" in
            S|P|PI) ;;
            *) die "prof: route must be S, P or PI (got '$FORM')" ;;
        esac
        ;;
esac

# PASS_CACHE at entry must be the product default (unset) or 1.
case "${GGML_GAUDI_PASS_CACHE:-}" in
    ''|1) ;;
    *) die "GGML_GAUDI_PASS_CACHE='${GGML_GAUDI_PASS_CACHE}' at entry (want unset or 1)" ;;
esac

# Never a launch form "default" (it reset the card twice), and never carry an
# inherited form: the driver sets the form explicitly, per arm.
case "${GGML_GAUDI_TPC_LAUNCH_FORM:-}" in
    '') ;;
    default) die "GGML_GAUDI_TPC_LAUNCH_FORM=default is never allowed (it reset the card twice)" ;;
    *) die "inherited GGML_GAUDI_TPC_LAUNCH_FORM='${GGML_GAUDI_TPC_LAUNCH_FORM}' at entry; the driver sets the form per arm" ;;
esac

# Any inherited GGML_GAUDI_TPC_CMD* is refused (traps 69-118).
# Refuse only a NON-EMPTY inherited value: the compose file declares these as
# `${VAR:-}`, so they are present and EMPTY on every run (the first card worker
# met that and could not start).
for _c in $(env | sed -n 's/^\(GGML_GAUDI_TPC_CMD[A-Za-z0-9_]*\)=..*/\1/p' | sort -u); do
    die "inherited $_c is refused (GGML_GAUDI_TPC_CMD* is never forwarded)"
done

init_tree
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }

# Recipe -> the run_arm globals.
R_KIND=''; R_MODEL=''; R_ROUTE=''; R_FORM=''; R_DECODE24=0; R_MERGE=0; R_QUEUE=0
case "$CMD" in
    device)   R_KIND=device; R_MODEL="$M1";  R_ROUTE=PASS ;;
    sep)      R_KIND=sep;                   R_ROUTE=PASS; R_FORM="$FORM" ;;
    suite)    R_KIND=suite;                 R_ROUTE=PASS; R_FORM="$FORM" ;;
    suiteq)   R_KIND=suite;                 R_ROUTE=PASS; R_FORM=''; R_QUEUE=1 ;;
    text1b)   R_KIND=text;  R_MODEL="$M1"
              [ "$ARM" = S ] && R_ROUTE=SHIPPED || R_ROUTE=PASS
              R_FORM="$FORM"
              [ "$ARM" = M_TEXT ] && R_MERGE=1 || true
              [ "$ARM" = Q_TEXT ] && R_QUEUE=1 || true ;;
    text27b)  R_KIND=text;  R_MODEL="$M27"
              [ "$ARM" = S ] && R_ROUTE=SHIPPED || R_ROUTE=PASS
              R_FORM="$FORM"
              [ "$ARM" = M_TEXT ] && R_MERGE=1 || true
              [ "$ARM" = Q_TEXT ] && R_QUEUE=1 || true ;;
    bench1b)  R_KIND=bench; R_MODEL="$M1"
              [ "$ARM" = S ] && R_ROUTE=SHIPPED || R_ROUTE=PASS
              R_FORM="$FORM"
              [ "$ARM" = P24 ] && R_DECODE24=1 || true
              [ "$ARM" = PM ] && R_MERGE=1 || true
              [ "$ARM" = PQ ] && R_QUEUE=1 || true ;;
    bench27b) R_KIND=bench; R_MODEL="$M27"
              [ "$ARM" = S ] && R_ROUTE=SHIPPED || R_ROUTE=PASS
              R_FORM="$FORM"
              [ "$ARM" = P24 ] && R_DECODE24=1 || true
              [ "$ARM" = PM ] && R_MERGE=1 || true
              [ "$ARM" = PQ ] && R_QUEUE=1 || true ;;
    prof)     R_KIND=prof
              case "$ARM" in
                  27b) R_MODEL="$M27" ;;
                  1b)  R_MODEL="$M1"  ;;
              esac
              # The third positional is the ROUTE on this subcommand. S shipped;
              # P the pass with its default form (R_FORM stays empty); PI the
              # pass with the vendor_init launch form (h1326 Item 1), so the
              # profile can be taken under the form the lane is measuring.
              case "$FORM" in
                  S)  R_ROUTE=SHIPPED ;;
                  P)  R_ROUTE=PASS ;;
                  PI) R_ROUTE=PASS; R_FORM=vendor_init ;;
              esac ;;
esac
case "$R_KIND" in
    device)    DISP="device" ;;
    sep|suite) DISP="$CMD $FORM" ;;
    *)         DISP="$CMD $ARM${FORM:+ $FORM}" ;;
esac

say "== $PFX $DISP $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) =="
say "  build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "  binaries: llama-bench=$(md5of ./llama-bench) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) llama-cli=$(md5of ./llama-cli) test-backend-ops=$(md5of ./test-backend-ops)"
say "  build type: $([ "$PROF" -eq 1 ] && echo 'PROFILING (GGML_GAUDI_PROFILING)' || echo 'release')"
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"
say "  PASS_CACHE at entry: ${GGML_GAUDI_PASS_CACHE:-<unset>}"

run_arm || exit $?
say "[$PFX $DISP] DONE"
exit 0
