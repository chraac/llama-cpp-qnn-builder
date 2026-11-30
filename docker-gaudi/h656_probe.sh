#!/bin/bash
# h656 ARM 0 -- does the machine survive scal_init?
#
# h655 (the allocator gate) found the campaign missing this rung. `scal_init`
# reserves the whole DRAM as scal's FullPool (scal_init_gaudi2.cpp:318-333) and
# rebinds every engine SOB (resetQMANs / configureEngines). Three shipped
# *services* on the operand path had never been exercised after it:
#
#   (a) hlthunk_host_memory_map + a copy round-trip
#       the -nkvo host KV cache the TPCs read/write (P1a default-on). A mapping,
#       not a DRAM allocation; scal's host_shared is 128 MB, too small to
#       replace it, so a failure forces a placement change.
#   (b) the completion DB -- mapped-CB CQ + SM monitor/SOB, one waited TPC op
#       (the sched/MME carrier's wait path, gaudi-completion.cpp:136-211).
#   (c) one TPC launch through the shipped hlthunk_session::submit_at -- the
#       legacy direct-CS form, never exercised under scal_init.
#
# Nothing is DRAM-allocated: after scal_init there is none, and before it scal
# refuses (rc -5). (a) uses host pages, (b) the driver's mapped-CB pool, (c) the
# fixed SRAM window (ELF + operands + CB staged there by LIN_DMA, rung_tpc_launch's
# default layout). That is the only allocator-free form of the launch.
#
# PASS = a, b, c. Any failure => the finding is service/transport, NOT the
# allocator; STOP, do not start the operand move.
#
# A device FAULT ends the lane: no variant sweep, no retry, no second command
# form. Never program a core address into a device engine; no ARC0 DCCM read.
#
# Usage: ./h656_probe.sh
#   H656_ARM=all|a|b|c    arms to run (default all; gated in order)
#   H656_CFG=<path>       scal config (default ":/default.json")
#   H656_N=<elements>     add_f32 elements for (c) (default 4096)
#   H656_SLEEP=<ms>       wait after the (c) CS (default 100)
#   H656_SETTLE_MS=<ms>   wait before teardown (default 1000, h627.25)
set -u

# positional knobs: `arm=b`, `qid=132`, `cfg=PATH`, `n=4096`, `sleep=100`,
# `settle=1000`. The `-- <cmd>` path splits on ; | &&, so a single word-list is
# the only way to reach the rung's env without a compose row (the --env trap).
for _a in "$@"; do
    case "$_a" in
        arm=*)    H656_ARM="${_a#arm=}" ;;
        qid=*)    H656_QID="${_a#qid=}" ;;
        cfg=*)    H656_CFG="${_a#cfg=}" ;;
        n=*)      H656_N="${_a#n=}" ;;
        sleep=*)  H656_SLEEP="${_a#sleep=}" ;;
        settle=*) H656_SETTLE_MS="${_a#settle=}" ;;
        override=*) H656_OVERRIDE="${_a#override=}" ;;
        *) echo "h656: unknown arg '$_a'" >&2; exit 2 ;;
    esac
done

[ -d /mnt/build_gaudi ] || { echo "h656: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h656: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
ARM="${H656_ARM:-all}"
LOG="$OUT/h656_arm0_${ARM}.$REV.log"
: > "$LOG"

# A fault stops the lane. A clean API refusal or a dead service is NOT a fault
# and must not match this.
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err'

echo "===== h656 arm0 (arm=$ARM) rev=$REV =====" | tee -a "$LOG"
# env -u: the arm must run the SHIPPED config ("/default.json"), not a patch
# `override=PATH` keeps one, for config experiments (h1154).
if [ -n "${H656_OVERRIDE:-}" ]; then
    _cfg_env="SCAL_CFG_OVERRIDE_PATH=$H656_OVERRIDE"
else
    _cfg_env="-u SCAL_CFG_OVERRIDE_PATH"
fi
# shellcheck disable=SC2086
env $_cfg_env\
    GAUDI_H656_ARM="$ARM" \
    GAUDI_H656_CFG="${H656_CFG:-:/default.json}" \
    GAUDI_H656_QID="${H656_QID:-20}" \
    GAUDI_H656_N="${H656_N:-4096}" \
    GAUDI_H656_SLEEP="${H656_SLEEP:-100}" \
    GAUDI_H656_SETTLE_MS="${H656_SETTLE_MS:-1000}" \
    ./gaudi-bringup h656_arm0 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "h656: gaudi-bringup rc=$rc" | tee -a "$LOG"

if grep -qE "$FAULT_RE" "$LOG"; then
    echo "h656: DEVICE FAULT signature in the log -- the lane ends here (no retry)" | tee -a "$LOG"
    exit 3
fi

# summary: one line per arm, read from the rung's own [H656 ...] rows
grep -E '^\[H656 ' "$LOG" | sed 's/^/  /' | tee -a "$LOG"
case "$rc" in
    0) echo "h656 RESULT: PASS -- the machine survives scal_init (a/b/c); the operand move may start" | tee -a "$LOG" ;;
    *) echo "h656 RESULT: FAIL rc=$rc -- service/transport, not allocator; STOP" | tee -a "$LOG" ;;
esac
exit "$rc"
