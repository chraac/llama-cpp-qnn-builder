#!/bin/bash
# h1268 item 3 -- the PRE-CARD gate for the SPMU 10-TPC fingerprint. NO CARD,
# NO MODEL LOAD. The fingerprint itself is the NEXT round's first model-free
# slot; this script only proves the rebuilt tree is ready for it.
#
# Prepared command (verbatim; do NOT run this round):
#
#   # builder host, after the NEXT round's rebuild at the tip:
#   cp docker-gaudi/h1247_spmu2.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host <card-host> -- env H1247_ROUNDS=3 H1247_TAG2=h1268_next ./h1247_spmu2.sh <rev>
#
# The five checks (all no-card):
#   (i)   build_rev.txt starts with <rev>
#   (ii)  the rebuilt gaudi-bringup's `probe_registry_selftest` rung PASSes,
#         and the _xr drop-in resolves to its own row (runs BEFORE the hlthunk
#         load, so no device / stub / LUT arena is involved)
#   (iii) ./kernels holds gemv_q4_0_blk128shuf_xr_gaudi2.o, and every pinned
#         substitution dir holds the object its arm's descriptor spells
#   (iv)  the geom10 arm is CONFIGURED to build 10 chunks: parts=10, mask=0xf,
#         17408x5120 = 10 items of 512 rows, and the launcher caps parts by
#         min(items, sram_parts_) -> 10 (the card arm re-proves it in the trace)
#   (v)   the four arms' object md5s are recorded before the card
#
# usage: bash docker-gaudi/h1268_probe.sh <rev> [build_gaudi_path]
#   env: BUILD_TREE (default <script>/../build_gaudi), H1247_DRIVER (default
#        <script>/h1247_spmu2.sh)
set -u

WANT_REV="${1:-}"
_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
TREE="${2:-${BUILD_TREE:-$_script_dir/../build_gaudi}}"
DRIVER="${H1247_DRIVER:-$_script_dir/h1247_spmu2.sh}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> [build_gaudi_path]" >&2; exit 1; }
[ -d "$TREE" ] || { echo "h1268: build tree '$TREE' not found" >&2; exit 2; }
TREE="$(cd "$TREE" && pwd)"
[ -f "$DRIVER" ] || { echo "h1268: driver '$DRIVER' not found" >&2; exit 2; }

PASS=0; FAIL=0
ok()   { PASS=$((PASS + 1)); printf '  OK    %s\n' "$*"; }
bad()  { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$*"; }

echo "== h1268 pre-card gate: the SPMU 10-TPC fingerprint (no card, no model) =="
echo "   tree   $TREE"
echo "   driver $DRIVER"

# (i) the rebuilt tree's revision
REV="$(tr -d '\r\n' < "$TREE/build_rev.txt" 2>/dev/null || true)"
case "$REV" in
    "$WANT_REV"*) ok "(i) build_rev.txt = $REV" ;;
    *)            bad "(i) build_rev.txt = '${REV:-missing}', not a '$WANT_REV' prefix" ;;
esac

# (ii) the resolver, executed on the rebuilt binary (before any hlthunk load)
BIN="$TREE/gaudi-bringup"
if [ -x "$BIN" ]; then
    SELFTEST="$("$BIN" probe_registry_selftest 2>&1)"; SELFTEST_RC=$?
    printf '%s\n' "$SELFTEST" | sed 's/^/      /'
    if [ "$SELFTEST_RC" -eq 0 ] &&
       printf '%s\n' "$SELFTEST" | grep -q '\[PROBE REG PASS\] ggml_gemv_q4_0_blk128shuf_xr'; then
        ok "(ii) probe_registry_selftest PASS; _xr resolves to its own row"
    else
        bad "(ii) probe_registry_selftest rc=$SELFTEST_RC (see the lines above)"
    fi
else
    bad "(ii) $BIN missing or not executable"
fi

# (iii) the tree object + every pinned substitution object
need_obj() { # <dir> <objname> <what>
    if [ -f "$1/$2" ]; then ok "(iii) $3: $1/$2"; else bad "(iii) $3 missing: $1/$2"; fi
}
need_obj "$TREE/kernels"          gemv_q4_0_blk128shuf_xr_gaudi2.o "tree xr object"
need_obj "$TREE/kernels_h1247/xp" gemv_q4_0_blk128shuf_xp_gaudi2.o "xp arm (in-plane)"
need_obj "$TREE/kernels_h1247/xr" gemv_q4_0_blk128shuf_xr_gaudi2.o "xr arm (reader-only)"
need_obj "$TREE/kernels_h126/stage4" gemv_q4_0_blk128shuf_xr_gaudi2.o "stage4 substitution anchor"
need_obj "$TREE/kernels_h126/const"  gemv_q4_0_blk128shuf_xr_gaudi2.o "const substitution arm"

# (iv) the geom10 arm's configured geometry (the launcher's cap arithmetic)
GEOM="$(grep -m1 -E '^[[:space:]]*run geom10 ' "$DRIVER" 2>/dev/null || true)"
if [ -z "$GEOM" ]; then
    bad "(iv) no 'run geom10' line in $DRIVER"
else
    # run geom10 <kname> <path> <k> <n> <parts> <mask> ...
    set -- $GEOM
    G_KNAME=${3:-}; G_K=${5:-}; G_N=${6:-}; G_PARTS=${7:-}; G_MASK=${8:-}
    G_ITEMS=$(( (${G_N:-0} + 511) / 512 ))
    G_MASK_LC="$(printf '%s' "$G_MASK" | tr 'A-F' 'a-f')"
    if [ "$G_KNAME" = "ggml_gemv_q4_0_blk128shuf_xr" ] && [ "$G_K" = "17408" ] &&
       [ "$G_N" = "5120" ] && [ "$G_PARTS" = "10" ] && [ "$G_MASK_LC" = "0xf" ] &&
       [ "$G_ITEMS" = "10" ] && [ "$G_PARTS" -le 24 ]; then
        ok "(iv) geom10: kname=$G_KNAME k=$G_K n=$G_N parts=$G_PARTS mask=$G_MASK items=$G_ITEMS -> launcher caps to 10 chunks"
    else
        bad "(iv) geom10 arm drifted: kname=$G_KNAME k=$G_K n=$G_N parts=$G_PARTS mask=$G_MASK items=$G_ITEMS"
    fi
fi

# (v) the four arms' object md5s, recorded before the card
echo "   (v) object md5s (recorded before the card):"
_md5_rec=0
for pair in "kernels:gemv_q4_0_blk128shuf_xr_gaudi2.o" \
            "kernels_h1247/xp:gemv_q4_0_blk128shuf_xp_gaudi2.o" \
            "kernels_h126/stage4:gemv_q4_0_blk128shuf_xr_gaudi2.o" \
            "kernels_h126/const:gemv_q4_0_blk128shuf_xr_gaudi2.o"; do
    d="${pair%%:*}"; f="${pair##*:}"
    if [ -f "$TREE/$d/$f" ]; then
        printf '      %s  %s/%s\n' "$(md5sum "$TREE/$d/$f" | awk '{print $1}')" "$d" "$f"
        _md5_rec=$((_md5_rec + 1))
    fi
done
if [ "$_md5_rec" -eq 4 ]; then ok "(v) four arm md5s recorded"; else bad "(v) only $_md5_rec/4 arm md5s recorded"; fi

echo "== h1268 pre-card gate: $PASS ok, $FAIL failed =="
echo "   fingerprint (NEXT round, model-free): cp docker-gaudi/h1247_spmu2.sh build_gaudi/ &&"
echo "     ./docker-gaudi/run_device.sh --host <card-host> -- env H1247_ROUNDS=3 H1247_TAG2=h1268_next ./h1247_spmu2.sh $WANT_REV"
[ "$FAIL" -eq 0 ] || exit 1
exit 0
