#!/bin/bash
# h178 -- the control and the constants: the 4-block A/B body after the ship.
#
# h173 shipped the GDN body at GDN_ROW_BLOCKS 2. The losing 4-block body must
# stay LOADABLE BY NAME as the A/B control, and the three row-block constants
# must agree (kernel define, dispatch seam default, sim glue). h175 proved no
# probe launches BY DEFAULT; this proves the control still launches WHEN ASKED.
#
# Pre-registered (h178 plan):
#   control identity  with GGML_GAUDI_GDN_KERNEL=ggml_gdn_red_x2q_rb4 the 27B
#                     greedy text hashes f5aecf77... and the trace shows the
#                     control body launching with 0 shipped-name launches;
#                     with the knob empty the shipped name launches and the
#                     control is 0.
#   constants         kernel #define GDN_ROW_BLOCKS 2, seam empty->2,
#                     GGML_GAUDI_GDN_ROW_BLOCKS 2, object count 186 (h173).
#   falsifier         a hash mismatch, 0 control traces, or any constant
#                     disagreeing -> the seam is dead or the glue mis-sizes a
#                     sim launch; STOP and record the disagreement.
#
# Arms: --run (two container invocations, one 27B load each) / --parse / --all
# Options: --host <h> --build-dir <tree>
#
# Traps: both claim knobs are mandatory or the trace is vacuous; llama-cli
# filters INFO without -v; -nkvo is a BOOLEAN for llama-cli; --env needs a
# compose-listed name (GGML_GAUDI_GDN_KERNEL is set inline, which needs no
# allowlist); a determinism hash of e3b0c442... is sha256("") -- fail it.
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
TREE="${TREE:-$ROOT/build_gaudi_final}"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
PYTHON="${PYTHON:-python}"

do_run=0
do_parse=0
ARMS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --run)   do_run=1; shift ;;
        --parse) do_parse=1; shift ;;
        --all)   do_run=1; do_parse=1; shift ;;
        --host)  HOST="$2"; shift 2 ;;
        --build-dir) TREE="$2"; shift 2 ;;
        --arms)  ARMS="$2"; shift 2 ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done
if [ $((do_run + do_parse)) -eq 0 ]; then
    do_run=1
    do_parse=1
fi
[ -z "$ARMS" ] && ARMS="control shipped"

echo "h178 control/constants lane: run=$do_run parse=$do_parse arms='$ARMS'"
echo "  tree : $TREE"
echo "  host : $HOST"
echo "  logs : $LOGDIR"

# The in-container wrapper. Two arms, ONE 27B load each, so each arm is its
# own container invocation (2 loads in one container is the host's ceiling and
# two separate runs are unambiguous).
make_wrapper() {
    local w="$TREE/h178_arm.sh"
    cat > "$w" <<'EOS'
#!/bin/bash
set -u
tag="${1:-}"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
M27=models/Qwen3.8-27B-q4.gguf
case "$tag" in
  control) K=ggml_gdn_red_x2q_rb4 ;;
  shipped) K= ;;
  *) echo "usage: $0 control|shipped"; exit 2 ;;
esac
mkdir -p "$OUT"
GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_Q8_TRACE=1 \
GGML_GAUDI_GDN_KERNEL="$K" \
  ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 \
    -ngl 99 -nkvo -st --temp 0 -v \
    > "$OUT/h178_${tag}.${REV}.raw" 2> "$OUT/h178_${tag}.${REV}.log"
st=$?
echo "=== h178 arm $tag exit $st (rev $REV) ==="
# project method (h173_probe.sh): hash the GENERATION only -- drop the loader
# progress line, the "[ Prompt: ... ]" banner and the per-build `build :` line,
# and print without the trailing newline (md5sum < file would change the hash).
gen=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$OUT/h178_${tag}.${REV}.raw")
printf '%s' "$gen" > "$OUT/h178_${tag}.${REV}.gen"
echo "text_md5: $(printf '%s' "$gen" | md5sum | awk '{print $1}')"
echo "traces by kernel:"
grep -o 'launch trace: [A-Za-z0-9_]* entry' "$OUT/h178_${tag}.${REV}.log" \
  | sort | uniq -c | sed 's/^/  /'
echo "shipped_entry: $(grep -c 'launch trace: ggml_gated_delta_net_f32 entry' "$OUT/h178_${tag}.${REV}.log" || true)"
echo "control_entry: $(grep -c 'launch trace: ggml_gdn_red_x2q_rb4 entry' "$OUT/h178_${tag}.${REV}.log" || true)"
exit 0
EOS
    chmod +x "$w"
    # LF check (a CRLF shebang fails with a confusing exec error)
    if grep -q $'\r' "$w"; then
        echo "FAIL: wrapper has CRLF line endings"
        return 1
    fi
    echo "wrapper: $w"
}

run_arm() {
    make_wrapper || return 1
    local arm
    for arm in $ARMS; do
        echo "=== RUN arm $arm ==="
        bash "$ROOT/docker-gaudi/run_device.sh" \
            --host "$HOST" \
            --build-dir "$TREE" \
            -- ./h178_arm.sh "$arm" \
            || { echo "FAIL: run_device.sh exited $? for arm $arm"; return 1; }
    done
    echo "logs fetched into $LOGDIR"
}

parse_arm() {
    cd "$ROOT" || return 1
    local arm raw log rev gen
    printf '%-10s %-32s %8s %8s %8s\n' arm text_md5 shipped control rb4
    for arm in $ARMS; do
        raw=$(ls -1t "$LOGDIR"/h178_${arm}.*.raw 2>/dev/null | head -n 1)
        if [ -z "$raw" ]; then
            echo "FAIL: no fetched h178_${arm}.*.raw under $LOGDIR"
            return 1
        fi
        log="${raw%.raw}.log"
        rev="$(basename "$raw")"; rev="${rev#h178_${arm}.}"; rev="${rev%.raw}"
        gen="${raw%.raw}.gen"
        local md5 shipped control rb4 gtxt
        # project method (h173_probe.sh): command substitution strips the
        # trailing newline, then printf '%s' hashes the text without one.
        gtxt=$(grep -v -e '^Loading model\.\.\.' -e '^\[ Prompt:' -e '^build *:' "$raw")
        if [ -z "$gtxt" ]; then
            md5="EMPTY"
        else
            md5=$(printf '%s' "$gtxt" | md5sum | awk '{print $1}')
        fi
        if [ "$md5" = "e3b0c44298fc1c149afbf4c8996fb924" ]; then
            echo "FAIL: arm $arm hashed sha256(\"\")"
            return 1
        fi
        shipped=$(grep -c 'launch trace: ggml_gated_delta_net_f32 entry' "$log" || true)
        control=$(grep -c 'launch trace: ggml_gdn_red_x2q_rb4 entry' "$log" || true)
        rb4=$(grep -c 'launch trace: ggml_gated_delta_net_f32_rb4 entry' "$log" || true)
        printf '%-10s %-32s %8s %8s %8s\n' "$arm" "$md5" "$shipped" "$control" "$rb4"
        echo "  rev=$rev raw=$raw"
    done
    echo
    echo "constants (source, read beside the built tree):"
    echo "  kernel define : $(grep -m1 '^#define GDN_ROW_BLOCKS' "$ROOT/../llama.cpp/ggml/src/ggml-gaudi/kernels/gated_delta_net_f32_gaudi2.c" 2>/dev/null || echo 'not found')"
    echo "  glue constant : $(grep -m1 'GGML_GAUDI_GDN_ROW_BLOCKS =' "$ROOT/../llama.cpp/ggml/src/ggml-gaudi/kernels/glue/entry_points.hpp" 2>/dev/null || echo 'not found')"
    echo "  seam empty->2 : $(grep -m1 'return 2;' "$ROOT/../llama.cpp/ggml/src/ggml-gaudi/gaudi-ops.cpp" 2>/dev/null || echo 'not found')"
    echo "  kernel objects: $(ls "$TREE"/kernels/*.o 2>/dev/null | wc -l) (*.o in the built tree; compare to h173's 186)"
    return 0
}

if [ "$do_run" -eq 1 ]; then run_arm || exit 1; fi
if [ "$do_parse" -eq 1 ]; then parse_arm || exit 1; fi
exit 0
