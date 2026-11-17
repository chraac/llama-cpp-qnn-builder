#!/bin/bash
# h461 -- the band as a standing instrument.
#
# WHY THIS EXISTS
#   h447 measured the cross-container reproducibility band once, by hand: on
#   identical binaries 27B pp32 moved +2.25 %, 27B tg16 -0.90 %, 1B Q4_K_M
#   tg16 -0.23 % and 3B pp32 +0.56 % between two containers. Every claim in the
#   round is judged against that band, but until now a human had to remember to
#   re-run the right four cells in two containers with the right flags. This
#   script is the band: one entry point, the same four h447 cells, N=5 per cell
#   per container, and a machine-readable bar file that a claim probe must
#   consult. A delta below the bar is not a cell.
#
# METHOD
#   The pass arms re-derive no flags: they invoke h447_probe.sh's `band` arm
#   (the historical record) once with H447_TAG=a and once with H447_TAG=b, each
#   pass in its own container. Per cell the instrument reports:
#     within-sd      the larger of the two passes' relative `+-` (llama-bench's
#                    `+-` is the spread of the N=5 repeats, not the sd of a
#                    mean; this is the conservative, round-up choice)
#     between-delta  (mean_b - mean_a) / mean_a * 100
#     bar            min_delta = max(2 * within_sd, |between_delta|), rounded UP
#                    to the next 0.1 -- the minimum measurable delta at ~95 %
#   Every log must carry the hlthunk card attestation and no MOCK line, and all
#   four cells must parse; otherwise the instrument refuses to write a bar.
#   Deliberately, an empty generation (no `| ppNN | value +- sd |` row) is the
#   same refusal as a missing attestation: a band from nothing is nothing.
#
# USAGE
#   band.sh pass-a | pass-b     run one container pass of the four h447 cells
#   band.sh sum                 read both passes, print the table and refresh
#                               band_bar.def
#   band.sh --check <cell> <delta>
#                               exit 0 if |delta| >= the cell's bar,
#                                    1 if |delta| <  the cell's bar,
#                                    2 if no bar file / no row for the cell /
#                                      the bar's rev != build_rev.txt
#   band.sh --selftest          card-free; a planted bar file proves the three
#                               --check exit codes (0, 1, 2)
#
# CELLS (exactly h447's four; the names used in band_bar.def and --check)
#   27b-pp32   27b-tg16   1b-tg16   3b-pp32
#
# TWO-CONTAINER PROTOCOL
#   The pass arms run inside the device container (needs /mnt/build_gaudi,
#   llama-bench, h447_probe.sh and models/); `sum` normally runs on the dev box
#   after run_device.sh fetched the logs. Stage the scripts the same way every
#   probe is staged:
#
#     cp docker-gaudi/tools/band.sh docker-gaudi/tools/band_bar.def \
#        docker-gaudi/h447_probe.sh build_gaudi/
#     ./docker-gaudi/run_device.sh --host U@H -- bash ./band.sh pass-a
#     ./docker-gaudi/run_device.sh --host U@H -- bash ./band.sh pass-b
#     bash docker-gaudi/tools/band.sh sum
#
#   `sum` refuses unless both pass logs exist, are attested, and carry the rev
#   in build_gaudi/build_rev.txt. It then refreshes this directory's
#   band_bar.def (or $BAND_BAR when set).
#
# ENV
#   BAND_BUILD_DIR   build tree holding build_rev.txt (default: the device
#                    container's /mnt/build_gaudi, else <builder>/build_gaudi)
#   BAND_LOG_DIR     where the pass logs live (default: the container's
#                    $RUN_LOG_PATH/gaudi, else <builder>/run_logs/gaudi/device)
#   BAND_BAR         the bar file to read/write (default: this script's
#                    band_bar.def on the dev box; $BAND_LOG_DIR/band_bar.def in
#                    the container, whose build_gaudi mount is read-only)
#
# band_bar.def (plain table; `#` comments allowed; one row per cell):
#   cell | within_sd_pct | between_delta_pct | min_delta_pct | rev | timestamp
#   min_delta_pct is the pre-registered bar consumed by `--check`.
#
# A MOCK line or a missing [gaudi-device] attestation voids a pass (h447).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_cells='27b-pp32 27b-tg16 1b-tg16 3b-pp32'

_in_container() { [ -f /mnt/build_gaudi/build_rev.txt ]; }
_builder_root() { ( cd "$_script_dir/../.." && pwd ); }

_build_dir_now() {
  if [ -n "${BAND_BUILD_DIR:-}" ]; then printf '%s' "$BAND_BUILD_DIR"
  elif _in_container; then printf '%s' /mnt/build_gaudi
  else printf '%s' "$(_builder_root)/build_gaudi"; fi
}

_log_dir_now() {
  if [ -n "${BAND_LOG_DIR:-}" ]; then printf '%s' "$BAND_LOG_DIR"
  elif _in_container; then printf '%s' "${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
  else printf '%s' "$(_builder_root)/run_logs/gaudi/device"; fi
}

_rev() {
  local f; f="$(_build_dir_now)/build_rev.txt"
  if [ -f "$f" ]; then tr -d '[:space:]' < "$f"; else printf 'unknown'; fi
}

# The bar file to read: BAND_BAR, then the canonical repo copy, then a staged
# copy in the build tree, then the write target (which may not exist yet).
_bar_path() {
  local b
  if [ -n "${BAND_BAR:-}" ]; then printf '%s' "$BAND_BAR"; return; fi
  if [ -f "$_script_dir/band_bar.def" ]; then printf '%s' "$_script_dir/band_bar.def"; return; fi
  b="$(_build_dir_now)/band_bar.def"
  if [ -f "$b" ]; then printf '%s' "$b"; return; fi
  _bar_write_path
}

# The bar file to write: on the dev box the versioned copy next to this script;
# in the container the run-log dir (the only writable mount) so the file is
# fetched back with the logs.
_bar_write_path() {
  if [ -n "${BAND_BAR:-}" ]; then printf '%s' "$BAND_BAR"
  elif ! _in_container && [ -d "$_script_dir" ]; then printf '%s' "$_script_dir/band_bar.def"
  else printf '%s' "$(_log_dir_now)/band_bar.def"; fi
}

_attest_log() { # $1 = log
  local f="$1"
  if [ ! -f "$f" ]; then
    echo "  !! missing log: $f" >&2; return 1
  fi
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$f"; then
    echo "  !! no device attestation (hlthunk card line): $f" >&2; return 1
  fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$f"; then
    echo "  !! MOCK launcher -- not a Gaudi2 run: $f" >&2; return 1
  fi
  return 0
}

_cell_spec() { # cell -> "<log-stem> <test tag>"
  case "$1" in
    27b-pp32) printf 'h447_band27 pp32' ;;
    27b-tg16) printf 'h447_band27 tg16' ;;
    1b-tg16)  printf 'h447_band1b tg16' ;;
    3b-pp32)  printf 'h447_band3b pp32' ;;
    *) return 1 ;;
  esac
}

_cell_raw() { # $1 = log, $2 = test tag -> "mean sd" (t/s), else 1
  local f="$1" t="$2" line
  [ -f "$f" ] || return 1
  line=$(grep -E "\|[[:space:]]*${t}[[:space:]]*\|" "$f" | tail -1)
  [ -n "$line" ] || return 1
  printf '%s\n' "$line" \
    | grep -oE '[0-9]+([.][0-9]+)?[[:space:]]*±[[:space:]]*[0-9]+([.][0-9]+)?' \
    | tail -1 \
    | sed -E 's/[[:space:]]*±[[:space:]]*/ /'
}

_run_pass() { # $1 = a|b
  local tag="$1" build probe rev rc=0 cell vals f stem test
  build="$(_build_dir_now)"
  probe="$build/h447_probe.sh"
  rev="$(_rev)"

  if ! _in_container; then
    echo "band pass: this arm runs inside the device container (/mnt/build_gaudi is not mounted)" >&2
    echo "  see the TWO-CONTAINER PROTOCOL in the header" >&2
    return 2
  fi
  if [ ! -f "$build/build_rev.txt" ]; then
    echo "band pass: no $build/build_rev.txt" >&2; return 2
  fi
  if [ "$rev" = unknown ]; then
    echo "band pass: cannot derive the rev from $build/build_rev.txt" >&2; return 2
  fi
  if [ ! -f "$probe" ]; then
    echo "band pass: $probe not found (the arm reuses h447_probe.sh's band arm;" >&2
    echo "  copy docker-gaudi/h447_probe.sh into build_gaudi/ first)" >&2
    return 2
  fi
  if [ ! -x "$build/llama-bench" ] && [ ! -f "$build/llama-bench" ]; then
    echo "band pass: no llama-bench in $build" >&2; return 2
  fi

  echo "=== band pass $tag (rev $rev) ==="
  # The h447 arm writes $RUN_LOG_PATH/gaudi/h447_band*.{a,b}.$REV.log. Point it
  # at the instrument's log dir so sum reads exactly what the pass wrote.
  local ld; ld="$(_log_dir_now)"
  case "$ld" in
    */gaudi) export RUN_LOG_PATH="${ld%/gaudi}" ;;
  esac

  H447_TAG="$tag" bash "$probe" band || {
    echo "band pass $tag: h447's band arm failed" >&2; return 1; }

  for cell in $_cells; do
    read -r stem test <<EOF
$(_cell_spec "$cell")
EOF
    f="$ld/$stem.$tag.$rev.log"
    _attest_log "$f" || { rc=1; continue; }
    vals="$(_cell_raw "$f" "$test")" || {
      echo "  !! $cell: no '$test' row (empty generation?) in $f" >&2
      rc=1; continue; }
    printf '  %-9s %8s +- %-8s (t/s)\n' "$cell" "${vals% *}" "${vals#* }"
  done
  if [ "$rc" -ne 0 ]; then
    echo "band pass $tag: REFUSED (a log is missing/unattested or a cell is empty)" >&2
  else
    echo "band pass $tag: OK"
  fi
  return "$rc"
}

_sum() {
  local rev ld barout ts tmpf cell stem test tag f rc=0
  local ma sa mb sb within delta bar vals ra rb
  rev="$(_rev)"
  ld="$(_log_dir_now)"
  if [ "$rev" = unknown ]; then
    echo "sum: cannot derive the rev from $(_build_dir_now)/build_rev.txt" >&2
    return 2
  fi
  for tag in a b; do
    for stem in h447_band27 h447_band1b h447_band3b; do
      f="$ld/$stem.$tag.$rev.log"
      _attest_log "$f" || rc=1
    done
  done
  if [ "$rc" -ne 0 ]; then
    echo "sum: REFUSED -- need both N=5 container passes at rev $rev in $ld" >&2
    return 1
  fi

  printf '  %-9s %6s | %8s %6s | %8s %6s | %8s %5s\n' \
    cell '' 'pass-a' 'sd-a%' 'pass-b' 'sd-b%' 'delta%' 'bar%'
  for cell in $_cells; do
    read -r stem test <<EOF
$(_cell_spec "$cell")
EOF
    read -r ma sa <<EOF
$(_cell_raw "$ld/$stem.a.$rev.log" "$test")
EOF
    read -r mb sb <<EOF
$(_cell_raw "$ld/$stem.b.$rev.log" "$test")
EOF
    if [ -z "${ma:-}" ] || [ -z "${sa:-}" ] || [ -z "${mb:-}" ] || [ -z "${sb:-}" ]; then
      echo "sum: REFUSED -- $cell did not parse from both passes" >&2
      return 1
    fi
    vals=$(awk -v ma="$ma" -v sa="$sa" -v mb="$mb" -v sb="$sb" 'BEGIN{
      ra = (ma > 0) ? sa / ma * 100 : 0
      rb = (mb > 0) ? sb / mb * 100 : 0
      w  = (ra > rb) ? ra : rb
      d  = (ma > 0) ? (mb - ma) / ma * 100 : 0
      a  = (d < 0) ? -d : d
      x  = (2 * w > a) ? 2 * w : a
      n  = int(x * 10 + 1e-9); if (x * 10 > n + 1e-9) n++
      printf "%.4f %.4f %.4f %.4f %.1f\n", ra, rb, w, d, n / 10
    }')
    read -r ra rb within delta bar <<EOF
$vals
EOF
    printf '  %-9s %6s | %8s %6.2f | %8s %6.2f | %+8.2f %5s\n' \
      "$cell" '' "$ma" "$ra" "$mb" "$rb" "$delta" "$bar"
    # The h461 falsifier: |delta| > 3 * within-sd with no source change means
    # the band is session-dependent; say so (the record then needs a per-
    # session calibration, not this fixed number).
    if awk -v d="$delta" -v w="$within" 'BEGIN{ a = (d < 0) ? -d : d; exit !(w > 0 && a > 3 * w) }'; then
      echo "  !! $cell: |between-delta| > 3 x within-sd -- SESSION-DEPENDENT cell" >&2
    fi
  done

  barout="$(_bar_write_path)"
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  mkdir -p "$(dirname "$barout")" 2>/dev/null || true
  tmpf="$barout.tmp.$$"
  {
    echo "# band_bar.def -- the per-cell minimum measurable delta at 95 % (h461)."
    echo "#"
    echo "# Written by docker-gaudi/tools/band.sh sum from two containers x N=5 at"
    echo "# rev $rev on $ts. A claim probe calls"
    echo "#   band.sh --check <cell> <delta>"
    echo "# exit 0 = at/above the bar, 1 = below it, 2 = no bar / rev mismatch."
    echo "#"
    echo "# within_sd_pct is the larger of the two passes' relative '+-' (the"
    echo "# spread of the N=5 repeats, not the sd of a mean)."
    echo "# min_delta_pct = max(2 x within_sd_pct, |between_delta_pct|), rounded"
    echo "# UP to the next 0.1. Rounding up is deliberate: a bar too tight is"
    echo "# worse than one too loose."
    echo "#"
    echo "# cell | within_sd_pct | between_delta_pct | min_delta_pct | rev | timestamp"
    for cell in $_cells; do
      read -r stem test <<EOF
$(_cell_spec "$cell")
EOF
      read -r ma sa <<EOF
$(_cell_raw "$ld/$stem.a.$rev.log" "$test")
EOF
      read -r mb sb <<EOF
$(_cell_raw "$ld/$stem.b.$rev.log" "$test")
EOF
      awk -v c="$cell" -v ma="$ma" -v sa="$sa" -v mb="$mb" -v sb="$sb" \
          -v rev="$rev" -v ts="$ts" 'BEGIN{
        ra = (ma > 0) ? sa / ma * 100 : 0
        rb = (mb > 0) ? sb / mb * 100 : 0
        w  = (ra > rb) ? ra : rb
        d  = (ma > 0) ? (mb - ma) / ma * 100 : 0
        a  = (d < 0) ? -d : d
        x  = (2 * w > a) ? 2 * w : a
        n  = int(x * 10 + 1e-9); if (x * 10 > n + 1e-9) n++
        printf "%s | %.2f | %+.2f | %.1f | %s | %s\n", c, w, d, n / 10, rev, ts
      }'
    done
  } > "$tmpf" || { echo "sum: cannot write $tmpf" >&2; rm -f "$tmpf"; return 2; }
  mv -f "$tmpf" "$barout" || {
    echo "sum: cannot replace $barout" >&2; rm -f "$tmpf"; return 2; }
  echo "bar written: $barout"
  return 0
}

_check() { # $1 = cell, $2 = delta (percent, signed), exit 0/1/2
  local cell="$1" delta="$2" barf row bar rowrev cur
  case "$delta" in
    *%) delta="${delta%\%}" ;;
  esac
  if ! printf '%s' "$delta" | grep -qE '^[+-]?[0-9]+([.][0-9]+)?$'; then
    echo "band --check: delta '$2' is not a number (percent)" >&2; return 2
  fi
  barf="$(_bar_path)"
  if [ ! -f "$barf" ]; then
    echo "band --check: no bar file at $barf" >&2; return 2
  fi
  row=$(awk -F'|' -v c="$cell" '
    /^[[:space:]]*#/ { next }
    { x = $1; gsub(/^[ \t]+|[ \t]+$/, "", x); if (x == c) { print; exit } }' "$barf")
  if [ -z "$row" ]; then
    echo "band --check: no bar row for cell '$cell' in $barf" >&2; return 2
  fi
  bar=$(printf '%s\n' "$row" | awk -F'|' '{gsub(/^[ \t]+|[ \t]+$/, "", $4); print $4}')
  rowrev=$(printf '%s\n' "$row" | awk -F'|' '{gsub(/^[ \t]+|[ \t]+$/, "", $5); print $5}')
  cur="$(_rev)"
  if [ "$cur" = unknown ]; then
    echo "band --check: cannot derive the rev from $(_build_dir_now)/build_rev.txt" >&2
    return 2
  fi
  if [ "$rowrev" != "$cur" ]; then
    echo "band --check: bar rev '$rowrev' != build rev '$cur' (stale bar; re-run band.sh sum)" >&2
    return 2
  fi
  if ! printf '%s' "$bar" | grep -qE '^[0-9]+([.][0-9]+)?$'; then
    echo "band --check: malformed bar '$bar' for cell '$cell'" >&2; return 2
  fi
  if awk -v d="$delta" -v b="$bar" 'BEGIN{
      a = (d < 0) ? -d : d; exit !(a + 1e-9 >= b) }'; then
    printf 'band --check: %s |delta|=%s >= bar=%s  PASS\n' "$cell" "${delta#-}" "$bar"
    return 0
  fi
  printf 'band --check: %s |delta|=%s <  bar=%s  BELOW BAR\n' "$cell" "${delta#-}" "$bar"
  return 1
}

_selftest() {
  local tmp rev fails=0 got exp label
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/band_selftest.XXXXXX") || {
    echo "band --selftest: mktemp failed" >&2; return 2; }
  mkdir -p "$tmp/build_gaudi"
  printf 'selftestrev\n' > "$tmp/build_gaudi/build_rev.txt"
  rev='selftestrev'
  {
    echo '# planted by band.sh --selftest'
    echo "27b-pp32 | 0.73 | +2.25 | 2.30 | $rev | 1970-01-01T00:00:00Z"
    echo "1b-tg16 | 0.24 | -0.23 | 0.50 | $rev | 1970-01-01T00:00:00Z"
  } > "$tmp/band_bar.def"
  sed "s/$rev/otherrev/" "$tmp/band_bar.def" > "$tmp/band_bar_stale.def"

  _st() { # exp label cell delta [bar-file]
    local e="$1" l="$2" c="$3" d="$4" bf="${5:-}"
    local g
    if [ -n "$bf" ]; then
      ( BAND_BUILD_DIR="$tmp/build_gaudi" BAND_BAR="$bf" _check "$c" "$d" >/dev/null 2>&1 )
    else
      ( BAND_BUILD_DIR="$tmp/build_gaudi" BAND_BAR="$tmp/band_bar.def" _check "$c" "$d" >/dev/null 2>&1 )
    fi
    g=$?
    if [ "$g" -eq "$e" ]; then
      printf '  OK   %-38s --check %s %s -> exit %s\n' "$l" "$c" "$d" "$g"
    else
      printf '  FAIL %-38s --check %s %s -> exit %s (expected %s)\n' "$l" "$c" "$d" "$g" "$e"
      fails=$((fails + 1))
    fi
  }

  echo "=== band.sh --selftest (planted bar: 27b-pp32 bar 2.30, rev $rev) ==="
  _st 0 'above the bar'        27b-pp32 2.5
  _st 0 'exactly at the bar'   27b-pp32 -2.3
  _st 1 'below the bar'        27b-pp32 1.0
  _st 1 'below the 1B bar'     1b-tg16 0.4
  _st 2 'no row for the cell'  27b-tg16 9.9
  _st 2 'no bar file'          27b-pp32 2.5 "$tmp/does_not_exist.def"
  _st 2 'rev mismatch'         27b-pp32 2.5 "$tmp/band_bar_stale.def"

  rm -rf "$tmp"
  if [ "$fails" -ne 0 ]; then
    echo "band --selftest: FAIL ($fails case(s)) -- the check is not live"
    return 1
  fi
  echo "band --selftest: PASS (exit 0 above, exit 1 below, exit 2 no bar/rev)"
  return 0
}

_usage() {
  sed -n '/^# USAGE$/,/^# CELLS/p' "$0" | sed 's/^# \{0,1\}//'
}

case "${1:-}" in
  pass-a) _run_pass a; exit $? ;;
  pass-b) _run_pass b; exit $? ;;
  sum)    _sum;        exit $? ;;
  --check)
    if [ "$#" -ne 3 ]; then
      echo "usage: band.sh --check <cell> <delta>" >&2; exit 2
    fi
    _check "$2" "$3"; exit $? ;;
  --selftest) _selftest; exit $? ;;
  -h|--help)  _usage; exit 0 ;;
  '')         _usage; exit 2 ;;
  *)          echo "band.sh: unknown command '$1'" >&2; _usage; exit 2 ;;
esac
