#!/bin/bash
# h265 -- the card-free reachability re-audit and the d4 trace arm.
#
# Usage:
#   ./docker-gaudi/h265_audit.sh audit   # NO CARD: re-derive every
#                                        # GGML_GAUDI_* read in the backend and
#                                        # diff it against h169's audit
#   ./docker-gaudi/h265_audit.sh d4      # CARD: delegates to
#                                        # h262_closeout.sh d4 (one 27B load;
#                                        # the card slot is granted separately)
#
# Roots (override with the env vars): BUILDER_ROOT defaults to this script's
# parent directory; DEV_ROOT defaults to $BUILDER_ROOT/../llama.cpp.
# The audit is read-only. It does not build, does not docker run, and does not
# touch the card.
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BUILDER_ROOT=${BUILDER_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
DEV_ROOT=${DEV_ROOT:-$BUILDER_ROOT/../llama.cpp}
# h169's audit rev (dev). Its outcome is recorded in
# agent-plans/.../h169-defaults-reachability-audit-handover.md.
H169_REV=${H169_REV:-6fb948dcd}

GAUDI_DIR=$DEV_ROOT/ggml/src/ggml-gaudi
COMPOSE=$BUILDER_ROOT/docker-gaudi/docker-compose-run.yml
SCRIPTS_DIR=$BUILDER_ROOT/docker-gaudi

# The h169 read surface: every GGML_GAUDI_* string passed to one of the backend
# env helpers. Keep this in sync with the h169 method.
READ_RE='\b(getenv|env_on|env_flag|env_u32|env_off|timeout_from_env|gemv_env_u32)[[:space:]]*\([[:space:]]*"GGML_GAUDI_[A-Za-z0-9_]+"'
NAME_RE='GGML_GAUDI_[A-Za-z0-9_]+'

die() { echo "h265_audit: $*" >&2; exit 2; }
usage() {
    echo "usage: $0 {audit|d4}" >&2
    exit 2
}

case "${1:-}" in
    audit) ;;
    d4)
        [ -f "$BUILDER_ROOT/docker-gaudi/h262_closeout.sh" ] ||
            die "missing $BUILDER_ROOT/docker-gaudi/h262_closeout.sh"
        exec bash "$BUILDER_ROOT/docker-gaudi/h262_closeout.sh" d4
        ;;
    *) usage ;;
esac

[ -d "$GAUDI_DIR" ] || die "no backend tree at $GAUDI_DIR (set DEV_ROOT)"
[ -f "$COMPOSE" ]   || die "no compose file at $COMPOSE (set BUILDER_ROOT)"
git -C "$DEV_ROOT" rev-parse --verify --quiet "$H169_REV^{commit}" >/dev/null ||
    die "dev $DEV_ROOT has no commit $H169_REV (set H169_REV)"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/h265_audit.XXXXXX") || die "mktemp failed"
trap 'rm -rf "$TMP"' EXIT

# ---- extraction ----------------------------------------------------------
# working-tree read names (the source of truth, h169 method)
grep -rhoE "$READ_RE" "$GAUDI_DIR" --include='*.cpp' --include='*.h' |
    grep -oE "$NAME_RE" | sort -u > "$TMP/read"

# the h169 read surface at its recorded rev
git -C "$DEV_ROOT" grep -h -oE "$READ_RE" "$H169_REV" -- ggml/src/ggml-gaudi/ |
    grep -oE "$NAME_RE" | sort -u > "$TMP/read_h169"

# compose env entries, per service block (entry lines only: NAME: <value>)
compose_block() {
    awk -v svc="$1" '
        /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { s=$1; sub(/:$/, "", s); next }
        s == svc && match($0, /GGML_GAUDI_[A-Za-z0-9_]+:/) {
            n = substr($0, RSTART, RLENGTH); sub(/:$/, "", n); print n
        }
    ' "$COMPOSE" | sort -u
}
compose_block gaudi-run    > "$TMP/run"
compose_block gaudi-device > "$TMP/dev"
sort -u "$TMP/run" "$TMP/dev" > "$TMP/compose_union"

# names set with `env`/export inside a probe script (NAME=...)
: > "$TMP/probe"
for f in "$SCRIPTS_DIR"/*.sh; do
    [ -f "$f" ] || continue
    [ "$(basename "$f")" = "h265_audit.sh" ] && continue
    grep -hoE "${NAME_RE}=" "$f" >> "$TMP/probe" || true
done
sed 's/=$//' "$TMP/probe" | sort -u > "$TMP/probe_names"
mv "$TMP/probe_names" "$TMP/probe"

# default-on reads. Three forms:
#   env_off(NAME)                          -> ON unless the value is exactly "0"
#   inverted lambda  (nullptr/empty -> ON) -> ON when unset
#   extras below                           -> member-initializer defaults
#                                             (BATCH family, PUB_OP,
#                                             ORDER_FENCE_SO_WRITE), the
#                                             real-device WIDE_ACT default,
#                                             and LUT_REPLICATE's presence
#                                             read (ON whenever compose exports
#                                             it, which gaudi-device always
#                                             does and gaudi-run never does).
{
    grep -rhoE "env_off[[:space:]]*\\([[:space:]]*\"${NAME_RE}\"" "$GAUDI_DIR" \
        --include='*.cpp' --include='*.h' | grep -oE "$NAME_RE" || true
    while IFS= read -r f; do
        awk '
            /getenv\("GGML_GAUDI_[A-Za-z0-9_]+"\)/ {
                match($0, /GGML_GAUDI_[A-Za-z0-9_]+/)
                last = substr($0, RSTART, RLENGTH); next
            }
            last != "" && /return v == nullptr \|\| v\[0\] ==/ { print last }
            { last = "" }
        ' "$f"
    done < <(find "$GAUDI_DIR" -type f \( -name '*.cpp' -o -name '*.h' \))
    printf '%s\n' \
        GGML_GAUDI_BATCH \
        GGML_GAUDI_BATCH_PREVDEP \
        GGML_GAUDI_BATCH_RAWIN \
        GGML_GAUDI_PUB_OP \
        GGML_GAUDI_ORDER_FENCE_SO_WRITE \
        GGML_GAUDI_WIDE_ACT \
        GGML_GAUDI_LUT_REPLICATE
} | sort -u > "$TMP/default_on"

# ---- classification ------------------------------------------------------
comm -12 "$TMP/run" "$TMP/dev"                      > "$TMP/both_blocks"
comm -23 "$TMP/run" "$TMP/dev"                      > "$TMP/run_only"
comm -13 "$TMP/run" "$TMP/dev"                      > "$TMP/dev_only"
comm -23 "$TMP/read" "$TMP/compose_union"           > "$TMP/unlisted"
comm -12 "$TMP/unlisted" "$TMP/probe"               > "$TMP/probe_only"
comm -23 "$TMP/unlisted" "$TMP/probe"               > "$TMP/unreachable"
comm -13 "$TMP/read_h169" "$TMP/read"               > "$TMP/added"
comm -23 "$TMP/read_h169" "$TMP/read"               > "$TMP/removed"
comm -13 "$TMP/read" "$TMP/compose_union"           > "$TMP/stale_compose"

classify() {
    local n=$1
    if grep -qxF "$n" "$TMP/both_blocks"; then echo "both"
    elif grep -qxF "$n" "$TMP/run_only";   then echo "run-only"
    elif grep -qxF "$n" "$TMP/dev_only";   then echo "device-only"
    elif grep -qxF "$n" "$TMP/probe_only"; then echo "probe-only"
    else echo "unlisted"; fi
}
count() { wc -l < "$1" | tr -d ' '; }

# ---- report --------------------------------------------------------------
dev_rev=$(git -C "$DEV_ROOT" rev-parse --short=9 HEAD)
h169_rev=$(git -C "$DEV_ROOT" rev-parse --short=9 "$H169_REV^{commit}")
echo "== h265 reachability audit =="
echo "dev     $DEV_ROOT @ $dev_rev"
echo "builder $BUILDER_ROOT"
echo "h169    $h169_rev"
echo
echo "-- counts (read surface: ggml/src/ggml-gaudi/, h169 method) --"
printf 'total read   %s\n' "$(count "$TMP/read")"
printf 'both blocks  %s\n' "$(count "$TMP/both_blocks")"
printf 'device-only  %s\n' "$(count "$TMP/dev_only")"
printf 'run-only     %s\n' "$(count "$TMP/run_only")"
printf 'probe-only   %s\n' "$(count "$TMP/probe_only")"
printf 'unreachable  %s\n' "$(count "$TMP/unreachable")"
echo
echo "-- added since h169 --"
if [ -s "$TMP/added" ]; then
    while IFS= read -r n; do
        if grep -qxF "$n" "$TMP/default_on"; then d="default-ON"; else d="default-OFF"; fi
        printf '  %-40s %-12s %s\n' "$n" "$(classify "$n")" "$d"
    done < "$TMP/added"
else
    echo "  (none)"
fi
echo
echo "-- removed since h169 --"
[ -s "$TMP/removed" ] && sed 's/^/  /' "$TMP/removed" || echo "  (none)"
echo
echo "-- unreachable (listed in neither block, set by no probe) --"
[ -s "$TMP/unreachable" ] && sed 's/^/  /' "$TMP/unreachable" || echo "  (none)"
echo
echo "-- probe-only (not in compose; set by a probe script) --"
[ -s "$TMP/probe_only" ] && sed 's/^/  /' "$TMP/probe_only" || echo "  (none)"
echo
echo "-- compose entries no source reads --"
[ -s "$TMP/stale_compose" ] && sed 's/^/  /' "$TMP/stale_compose" || echo "  (none)"
echo
echo "-- default-on, gaudi-device only (cannot be disabled via gaudi-run) --"
comm -12 "$TMP/default_on" "$TMP/dev_only" | sed 's/^/  /'
echo "-- default-on, gaudi-run only (not forwarded by gaudi-device) --"
comm -12 "$TMP/default_on" "$TMP/run_only" | sed 's/^/  /'
echo

# The falsifier: a default-on knob that is read but reachable from no compose
# block and no probe script is the silent no-op class. It must print nothing.
finding=0
while IFS= read -r n; do
    grep -qxF "$n" "$TMP/default_on" || continue
    grep -qxF "$n" "$TMP/compose_union" && continue
    grep -qxF "$n" "$TMP/probe" && continue
    echo "FINDING: default-on but unreachable: $n"
    finding=1
done < "$TMP/read"
if [ "$finding" -eq 0 ]; then
    echo "-- falsifier: PASS (no default-on name is both unlisted and probe-less) --"
else
    echo "-- falsifier: FAIL (see FINDING above) --" >&2
    exit 1
fi
