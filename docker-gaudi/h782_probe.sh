#!/bin/bash
# h782 -- the >=9-distinct-staged-shape replay: does the ninth staged shape
# complete once the two init copies move off qid 0 and the witness stops polling
# the queue it fills?
#
# THE SEQUENCE. This is h738's >=9-shape sequence, not a reconstruction: h738's
# smoke (`docker-gaudi/h738_smoke.sh`, diagnosis arm `H738_OPS=ADD H738_PARAMS=''`)
# drives `test-backend-ops test -o ADD`, and h767 records that test-backend-ops
# feeds a NEW ADD shape every pass, so each shape is one new staged append:
#   v1 mailbox, v2 one-word, v3-v8 six distinct-shape appends, v9 never completes
#   (h738_on.31d1a05e1.log:162,167), then 129 EBUSY (:189).
# Under the h782 build (h773's design) the mailbox+one-word move to scal's PDMA
# TX completion group and the witness moves to a host-mapped word with no
# submission. Same binary, same shape feed: the ninth must now complete.
#
# COUNTED LINES (all grepped defensively; the build's exact prints are pinned by
# h782):
#   NINTH        ok iff >=9 shapes staged, the run rc=0, and no stall marker
#                (`word not reached` / `completion STALLED` / `... failed`) and
#                0 EBUSY; otherwise `stalled`. Prints the shape + stage counts.
#   EBUSY        count of `EBUSY` (the leak symptom; must be 0).
#   WITNESS_D2H  count of witness/staging d2h events riding `pdma_rx0` (must be
#                0 -- the witness no longer polls the copy qid). The one-time
#                `scal-copy: ready ... d2h pdma_rx0` banner is excluded.
#   INIT_BYTES   `exact` iff no init-copy failure marker (absence of
#                `batch: mailbox init copy failed`/`init copy failed`/`copy_h2d
#                ... failed`); `differs` if any is present.
#
# Env is exactly h782 item 2 plus GGML_GAUDI_BATCH=1 (the default; set so an
# inherited 0 cannot turn the staging path off -- not a second variable).
#
# Usage: h782_probe.sh nine
set -u
[ -d /mnt/build_gaudi ] || { echo "h782: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-backend-ops; [ -f "$BIN" ] || BIN=./bin/test-backend-ops
[ -f "$BIN" ] || { echo "h782: test-backend-ops not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
STALL_RE='word not reached|completion STALLED|staging_upload wait failed|batch: mailbox init copy failed|init copy failed|copy_h2d .*failed'

run_nine() {
    local log="$OUT/h782_nine.${REV}.log"
    {
        echo "=== h782 nine @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN  (sequence: h738 -> test-backend-ops test -o ADD -b GAUDI0)"
        echo "env: GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_BATCH=1"
    } >"$log" 2>&1
    local out rc
    out=$(env GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_STAGING_CG=1 \
              GGML_GAUDI_STAGING_QID="${GGML_GAUDI_STAGING_QID:-}" \
              GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_BATCH=1 \
              "$BIN" test -o ADD -p '' -b GAUDI0 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"

    local nshapes nstage ebusy stall wd2h raw_rx init ninth nword
    nshapes=$(printf '%s\n' "$out" | grep -cE '^[[:space:]]*ADD\(')
    nstage=$(printf '%s\n' "$out" | grep -cE 'arena staging')
    ebusy=$(printf '%s\n' "$out" | grep -c 'EBUSY')
    stall=$(printf '%s\n' "$out" | grep -Ec "$STALL_RE")
    # the POSITIVE marker: one line per completed staged shape (h782's host-page
    # witness prints it on every success). Without it, "ok" would be the mere
    # absence of failure markers -- the vacuity the driver was warned about.
    nword=$(printf '%s\n' "$out" | grep -c 'gaudi-h756-word] completion word')
    wd2h=$(printf '%s\n' "$out" | grep -E '(witness|staging|word).*pdma_rx0|pdma_rx0.*(witness|staging|word)' \
              | grep -v 'scal-copy: ready' | wc -l | tr -d ' ')
    raw_rx=$(printf '%s\n' "$out" | grep -c 'pdma_rx0')
    if printf '%s\n' "$out" | grep -Eq 'batch: mailbox init copy failed|init copy failed|copy_h2d .*failed.*mailbox'; then
        init=differs
    else
        init=exact
    fi

    if [ "$stall" -gt 0 ] || [ "$ebusy" -gt 0 ] || [ "$rc" -ne 0 ]; then
        ninth=stalled
    elif [ "$nword" -lt 9 ]; then
        ninth="(absent: $nword completion words < 9 -- the shapes did not each complete)"
    elif [ "$nstage" -ge 9 ] || [ "$nshapes" -ge 9 ]; then
        ninth=ok
    elif [ "$nshapes" -gt 0 ] || [ "$nstage" -gt 0 ]; then
        ninth="(absent: only $nshapes shapes / $nstage staged -- sequence did not reach 9)"
    else
        ninth="(absent: no ADD cases and no staging lines -- op not claimed on GAUDI0?)"
    fi

    echo "---- summary nine (rev=$REV) ----"
    echo "RESULT nine rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  shapes(ADD cases)=$nshapes stages(arena staging)=$nstage words(completion)=$nword stall_markers=$stall"
    echo "NINTH $ninth"
    echo "EBUSY $ebusy"
    echo "WITNESS_D2H $wd2h   (raw pdma_rx0 lines=$raw_rx; must be 0 witness d2h)"
    echo "INIT_BYTES $init"
    echo "  --- staging / witness evidence ---"
    printf '%s\n' "$out" | grep -E 'arena staging|-word\]|word not reached|witness|pdma_rx0' | grep -v 'scal-copy: ready' | tail -12 | sed 's/^/    /'
    echo "  --- test-backend-ops tail ---"
    printf '%s\n' "$out" | grep -E 'backends passed|^OK$|^FAIL$|not supported' | tail -4 | sed 's/^/    /'

    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT -- stop, read dmesg / journalctl -k" >&2
        return 2
    fi
    return $rc
}

case "${1:-}" in
    nine) run_nine; exit $? ;;
    *) echo "usage: $0 nine" >&2; exit 1;;
esac
