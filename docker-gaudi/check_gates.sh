#!/bin/bash
# check_gates.sh -- the card-free host gate set (h440, extended h463).
#
# These are the checks that must pass before a build is trusted. They run on
# the dev box (no card, no container) and read both repos:
#
#   probe_registry_check.py            the probe table, the ELF manifest, the
#                                      builder probe drivers and both compose
#                                      forwarding services agree
#   probe_registry_check.py --selftest the same checker, against planted drift:
#                                      it MUST exit 1, else the gate above is
#                                      vacuous
#   p1_race.sh --selftest              the determinism driver forwards the
#                                      recipe flags (kv + claims) and a planted
#                                      dropped flag is detected
#   check_recipe.sh --selftest         the regime preflight refuses a
#                                      prefill-dominant run and accepts a
#                                      decode-dominant one (h478/h483)
#   known_failures.def                 the pp1024 deployment ceiling is pinned:
#                                      the recorded failure still matches, and a
#                                      pp1024 success claim needs a GRANT row
#   device_classes.py                  the two device anchors reproduce (h491):
#                                      h445 device 63.398 within 5 % of 65.04
#                                      and h435 MUL_MAT 14.312 within 5 % of
#                                      14.307; both planted windows exit 2
#   prefill_curve.py --check           the four prefill points reproduce
#                                      (h491): 433.19 / 1411.87 / 2555.40 /
#                                      4921.66 ms inside their bands; a
#                                      perturbed point exits 2
#   staged spill reports (h1243)       check_spill_counts.cmake -- the REAL spill
#                                      gate -- re-run card-free over the staged
#                                      build_gaudi/kernels/*.spill.txt: every
#                                      report within budget; a re-created stale
#                                      report exits 1, no reports exits 2
#   decode_guard.sh --selftest (h1270) the decode guard's six rows (6/6: 1B/27B
#                                      PASS, census plant 3, text plant 1,
#                                      missing row 2, MOCK 1), the one-character
#                                      text plant repeated here, and -- when the
#                                      flagless 1B/27B pair is in run_logs -- the
#                                      real census + tg64 (mode equal) + text run
#
# The pin's own selftest plants a changed failure message and a claim without a
# grant; either passing the gate is a failure of the gate.  The two instruments
# are self-tested the same way (a planted window, a planted point) -- an
# instrument that has gone quiet passes everything, so it must fail the build.
#
# Exit: 0 = all gates pass, 1 = a gate failed, 2 = a gate could not run.
#
# Usage:
#   bash docker-gaudi/check_gates.sh [--dev <llama.cpp>] [--builder <dir>]
#
# Env: LLAMA_CPP_REPO overrides the dev repo (same variable the compile
# wrapper exports), PYTHON overrides the interpreter.

set -euo pipefail

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_dev="$(cd "$_script_dir/../.." &>/dev/null && pwd)/llama.cpp"
_builder="$(cd "$_script_dir/.." &>/dev/null && pwd)"

while (($#)); do
    case "$1" in
        --dev) _dev="$2"; shift 2 ;;
        --builder) _builder="$2"; shift 2 ;;
        *) echo "check_gates: invalid option $1"; exit 1 ;;
    esac
done

if [ -n "${LLAMA_CPP_REPO:-}" ]; then
    _dev="$LLAMA_CPP_REPO"
fi

_py="${PYTHON:-}"
if [ -z "$_py" ]; then
    # `python3` on Windows Git Bash can be the Microsoft Store alias stub: it
    # exists on PATH but exits non-zero. Probe each candidate for real.
    for _cand in python3 python; do
        if command -v "$_cand" >/dev/null 2>&1 && "$_cand" -c "import sys" >/dev/null 2>&1; then
            _py="$_cand"
            break
        fi
    done
fi
if [ -z "$_py" ]; then
    echo "check_gates: no working python3/python on PATH (set PYTHON=...)"
    exit 2
fi

_check="$_builder/docker-gaudi/tools/probe_registry_check.py"
if [ ! -f "$_check" ]; then
    echo "check_gates: $_check not found"
    exit 2
fi
if [ ! -f "$_dev/ggml/src/ggml-gaudi/tests/probe_bodies.def" ]; then
    echo "check_gates: $_dev is not a ggml-gaudi tree (no probe_bodies.def)"
    exit 2
fi

# ── the pp1024 known-failure pin (h463 item 1) ───────────────────────────────
#
# Card-free by construction: it validates the pin file and the claim surface,
# never a run. A FAIL row is the deployment ceiling in force -- its evidence
# must still quote the recorded message, so re-recording is forced when the
# failure moves. A success claim in docker-gaudi/*.md is only licensed by a
# GRANT row that names a record.
_pin_check() { # <docker-gaudi dir>  -> 0 pinned-and-consistent, 1 drift
    local dir="$1" pin="$1/known_failures.def" rc=0 row arm state evidence record hit
    local fail_msg='scratch: 2228224 B alloc/map failed'
    if [ ! -f "$pin" ]; then
        echo "  FAIL    pin file not found: $pin"
        return 1
    fi
    row=$(grep -E '^[[:space:]]*27B-pp1024[[:space:]]*\|' "$pin" || true)
    if [ -z "$row" ]; then
        echo "  FAIL    no 27B-pp1024 row in $pin"
        return 1
    fi
    if [ "$(printf '%s\n' "$row" | wc -l)" -ne 1 ]; then
        echo "  FAIL    more than one 27B-pp1024 row in $pin"
        return 1
    fi
    IFS='|' read -r arm state evidence record <<< "$row"
    state=$(printf '%s' "$state" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    evidence=$(printf '%s' "$evidence" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    record=$(printf '%s' "$record" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    case "$state" in
        FAIL)
            if [[ "$evidence" != *"$fail_msg"* ]]; then
                echo "  FAIL    pp1024 FAIL evidence no longer quotes: $fail_msg"
                echo "          (the failure moved -- re-record the pin, do not edit the quote)"
                rc=1
            fi
            ;;
        GRANT)
            if [ -z "$record" ] || [ -z "$evidence" ]; then
                echo "  FAIL    pp1024 GRANT needs a non-empty evidence and record"
                rc=1
            fi
            ;;
        *)
            echo "  FAIL    pp1024 state '$state' is neither FAIL nor GRANT"
            rc=1
            ;;
    esac
    # A success claim in a record file is a failure unless a GRANT licenses it.
    # (The pin file itself is excluded: its header documents the rule.)
    if [ "$state" != GRANT ]; then
        hit=$(grep -HniE 'pp1024' "$dir"/*.md 2>/dev/null \
              | grep -iE 'pass|green|works|supported|succeeds|fixed|resolved' \
              | grep -viE 'fail|not |never|no |cannot|without|ceiling|refus|unsupport' || true)
        if [ -n "$hit" ]; then
            echo "  FAIL    pp1024 success claim with no GRANT row:"
            printf '          %s\n' "$hit"
            rc=1
        fi
    fi
    return "$rc"
}

_pin_selftest() { # proves the pin gate is not vacuous
    local tmp ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    pin selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/base" "$tmp/msg" "$tmp/claim" "$tmp/grant"

    # SELF-FIXTURED FAIL baseline: the live row's state is not stable (h455
    # granted pp1024), so the gate's FAIL properties are proved against a
    # fixture this test owns, never against the live pin.
    cat > "$tmp/base/known_failures.def" <<'PIN'
# pin self-test fixture: a FAIL-baseline row, independent of the live pin
27B-pp1024 | FAIL | scratch: 2228224 B alloc/map failed | fixture (message-drift and no-grant plants)
PIN
    _pin_check "$tmp/base" >/dev/null 2>&1 \
        && echo "  OK      baseline FAIL pin passes" \
        || { echo "  FAIL    baseline FAIL pin did not pass"; ok=1; }

    # plant 1: the recorded message changed
    sed 's/scratch: 2228224 B/scratch: 4096 B/' "$tmp/base/known_failures.def" \
        > "$tmp/msg/known_failures.def"
    if _pin_check "$tmp/msg" >/dev/null 2>&1; then
        echo "  FAIL    a changed failure message still passed the pin"
        ok=1
    else
        echo "  OK      a changed failure message fails the pin"
    fi

    # plant 2: a pp1024 success claim with no grant
    cp "$tmp/base/known_failures.def" "$tmp/claim/"
    printf 'The 27B pp1024 cell passes at the new tip.\n' > "$tmp/claim/README.md"
    if _pin_check "$tmp/claim" >/dev/null 2>&1; then
        echo "  FAIL    a green pp1024 claim without a grant still passed"
        ok=1
    else
        echo "  OK      a green pp1024 claim without a grant fails the pin"
    fi

    # plant 3: the same claim WITH a grant row must pass (the grant direction)
    grep -v '^27B-pp1024' "$tmp/base/known_failures.def" > "$tmp/grant/known_failures.def"
    printf '27B-pp1024 | GRANT | h999 log: pp1024 68.0 t/s | h999 sweep record\n' \
        >> "$tmp/grant/known_failures.def"
    cp "$tmp/claim/README.md" "$tmp/grant/"
    _pin_check "$tmp/grant" >/dev/null 2>&1 \
        && echo "  OK      a grant row licenses the pp1024 claim" \
        || { echo "  FAIL    a valid GRANT row did not license the claim"; ok=1; }

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "PIN SELFTEST FAIL: the pp1024 pin no longer catches drift"
        return 1
    fi
    echo "PIN SELFTEST OK: the ceiling cannot be claimed or silently changed"
    return 0
}

# ── the two reproducibility instruments (h491) ───────────────────────────────
#
# device_classes.py pins the two device anchors (h445's 65.04 ms/token device,
# h435's 14.307 ms/token MUL_MAT); prefill_curve.py --check pins the four
# prefill points.  Both read logs already on disk -- no card, no build.  Each
# gate is followed by a planted defect that MUST exit 2, because a gate whose
# instrument has gone quiet is worse than none.
_dc="$_builder/docker-gaudi/tools/device_classes.py"
_pc="$_builder/docker-gaudi/tools/prefill_curve.py"
_dev_logs="$_builder/run_logs/gaudi/device"
_h445_csv="$_dev_logs/h445_prof.b4baab5fc.csv"
_h445_log="$_dev_logs/h445_prof.b4baab5fc.log"
_h435_csv="$_dev_logs/h435_tg16.2af5e2d14.csv"
_h435_log="$_dev_logs/h435_prof_tg16.2af5e2d14.log"
_sweep="$_dev_logs/h447_sweep2.b4baab5fc.log"

# _anchor <label> <csv> <log> <tag> -- require the instrument's <tag> line to
# say PASS.  device_classes.py exits 0 when a log carries no `Gaudi Timings:`
# blocks and prints "not measured" for anchor 2 (h445's log is such a log), so
# the PASS line -- not the exit code alone -- is what this gate reads.  A
# missing input, a miss, or a quiet anchor is exit 2 with a named reason.
_anchor() {
    local label="$1" csv="$2" log="$3" tag="$4" out rc=0
    if [ ! -f "$csv" ] || [ ! -f "$log" ]; then
        echo "  MISSING $label input: $csv / $log"
        return 2
    fi
    out=$("$_py" -I "$_dc" "$csv" "$log" \
          --anchor-device 65.04 --anchor-mulmat 14.307 2>&1) || rc=$?
    printf '%s\n' "$out" | grep -E 'device token|anchor [12] ' || true
    if printf '%s\n' "$out" | grep -qE "^${tag} .*PASS"; then
        return 0
    fi
    echo "  $label: '$tag' did not PASS (instrument exit $rc)"
    return 2
}

_gate_device() {
    if [ ! -f "$_dc" ]; then
        echo "  MISSING device_classes.py: $_dc"
        return 2
    fi
    echo "-- anchor 1: device ms/token (h445 pair)"
    _anchor h445 "$_h445_csv" "$_h445_log" 'anchor 1' || return $?
    echo "-- anchor 2: MUL_MAT ms/token (h435 pair: its log carries Gaudi Timings)"
    _anchor h435 "$_h435_csv" "$_h435_log" 'anchor 2' || return $?
    return 0
}

# The instrument must still bite: both planted windows are the historical
# traps, and each must exit 2.  If one passes, the anchors above are not
# evidence -- device_classes.py has gone vacuous.
_gate_device_selftest() {
    local win out rc ok=0
    for win in whole last-graphs; do
        rc=0
        out=$("$_py" -I "$_dc" "$_h445_csv" "$_h445_log" --window "$win" 2>&1) || rc=$?
        printf '%s\n' "$out" | grep -E 'device token|anchor 1 ' | sed 's/^/    /' || true
        if [ "$rc" -eq 2 ]; then
            echo "  OK      planted --window $win exits 2"
        else
            echo "  FAIL    planted --window $win did not exit 2 (exit $rc)"
            ok=1
        fi
    done
    return "$ok"
}

_curve() { # [<sweep>] -- the four pinned points against their bands
    local sweep="${1:-$_sweep}" rc=0
    if [ ! -f "$_pc" ]; then
        echo "  MISSING prefill_curve.py: $_pc"
        return 2
    fi
    "$_py" -I "$_pc" --check --sweep "$sweep" || rc=$?
    return "$rc"
}

# The curve instrument must still bite: one point moved 3.87 t/s (band 0.27)
# must exit 2, and a missing input must exit 2 naming the path -- never 0.
_gate_curve_selftest() {
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) \
        || { echo "  FAIL    curve selftest: mktemp failed"; return 2; }
    sed 's/73\.87 ± 0\.27/70.00 ± 0.27/' "$_sweep" > "$tmp/perturbed.log"
    if cmp -s "$_sweep" "$tmp/perturbed.log"; then
        echo "  FAIL    curve selftest: the plant did not change the log"
        ok=1
    fi
    rc=0
    "$_py" -I "$_pc" --check --sweep "$tmp/perturbed.log" \
        > "$tmp/plant.out" 2>&1 || rc=$?
    grep -E 'MISS|->' "$tmp/plant.out" | sed 's/^/    /' || true
    if [ "$rc" -eq 2 ]; then
        echo "  OK      a perturbed point exits 2"
    else
        echo "  FAIL    a perturbed point did not exit 2 (exit $rc)"
        ok=1
    fi
    rc=0
    "$_py" -I "$_pc" --check --sweep "$tmp/absent.log" \
        > "$tmp/absent.out" 2>&1 || rc=$?
    sed 's/^/    /' "$tmp/absent.out" || true
    if [ "$rc" -eq 2 ] && grep -qi 'missing input' "$tmp/absent.out"; then
        echo "  OK      a missing curve input exits 2 with a named reason"
    else
        echo "  FAIL    a missing curve input did not exit 2 with a named reason (exit $rc)"
        ok=1
    fi
    rm -rf "$tmp"
    return "$ok"
}

# h1072 -- the exact rung is a build gate: a body under the ABSOLUTE bar
# (max_abs <= 2^-19, max_rel <= 1.1e-4) is a red build, and the broken
# EXPECT_LE(r.max_ulp, 8u) that fired on the shipped body must never come back.
# This row is the cheap layer: it pins the ASSERT TEXT, not a body. The card
# layer (docker-gaudi/h1072_exact_gate.sh) is what catches a body defect.
_exact_test() { # <path> -> 0 if the bar is present and the old assert is gone
    local f=$1 ok=0
    [ -f "$f" ] || { echo "  FAIL    exact gate: $f not found"; return 2; }
    grep -q '1\.9073486328125e-06' "$f"        || { echo "  FAIL    exact gate: the 2^-19 absolute bar is missing"; ok=1; }
    grep -q 'EXPECT_LE(max_rel, 1\.1e-4)' "$f" || { echo "  FAIL    exact gate: the max_rel bar is missing"; ok=1; }
    grep -q 'GAUDI_EXACT_PLANT_ULPS' "$f"      || { echo "  FAIL    exact gate: the want-plant hook is missing"; ok=1; }
    grep -q 'GAUDI_EXACT_PLANT_GOT_ULPS' "$f"  || { echo "  FAIL    exact gate: the got-plant hook is missing"; ok=1; }
    grep -q 'GAUDI_EXACT_PLANT_DUMP_ULPS' "$f" || { echo "  FAIL    exact gate: the dump-plant hook is missing"; ok=1; }
    if grep -Eq '^[[:space:]]*EXPECT_LE\(r\.max_ulp, 8u\)' "$f"; then
        echo "  FAIL    exact gate: the broken EXPECT_LE(r.max_ulp, 8u) is back"; ok=1
    fi
    return "$ok"
}
_gate_exact_selftest() { # a copy with the old assert planted MUST exit 1
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    exact selftest: mktemp failed"; return 2; }
    sed 's/EXPECT_LE(max_abs, abs_bar)/EXPECT_LE(r.max_ulp, 8u)/' "$_exact_src" > "$tmp/planted.cpp"
    if cmp -s "$_exact_src" "$tmp/planted.cpp"; then
        echo "  FAIL    exact selftest: the plant did not change the file"; ok=1
    fi
    rc=0; _exact_test "$tmp/planted.cpp" > "$tmp/out" 2>&1 || rc=$?
    sed 's/^/    /' "$tmp/out" || true
    if [ "$rc" -eq 1 ]; then echo "  OK      a planted-old-assert copy exits 1"
    else echo "  FAIL    a planted-old-assert copy did not exit 1 (exit $rc)"; ok=1; fi
    rm -rf "$tmp"
    return "$ok"
}

# ── the 11-place ELF registration checker (P9 env allowlists, h1144) ─────────
#
# elf_manifest_check.py ties the manifest to the 11 registration places
# (kernels/CMakeLists.txt, the glue tables, BUILD_TARGETS, the env allowlists
# and the dispatch names). Until h1144 nothing ran it, so a forwarded dead knob
# (GGML_GAUDI_CS_GROUP) sat red for several rounds. This gate makes the P9 half
# load-bearing: every read knob must be forwarded by docker-compose-run.yml or
# classified in ENV_UNFORWARDED_OK, and every forwarded knob must be read. The
# checker needs --builder for the compose half, and a missing builder/compose
# would make P9 skip -- so the gate FAILS CLOSED (exit 2), never silently skips.
_emc="$_dev/ggml/src/ggml-gaudi/kernels/elf_manifest_check.py"
_emc_kernels="$_dev/ggml/src/ggml-gaudi/kernels"
_emc_backend="$_dev/ggml/src/ggml-gaudi"

_gate_elf_manifest() {
    if [ -z "${_builder:-}" ]; then
        echo "  FAIL    elf_manifest_check: --builder is empty (fail closed)"
        return 2
    fi
    if [ ! -f "$_emc" ]; then
        echo "  MISSING elf_manifest_check.py: $_emc"
        return 2
    fi
    if [ ! -f "$_builder/docker-gaudi/docker-compose-run.yml" ]; then
        echo "  FAIL    elf_manifest_check: compose not under $_builder (P9 would skip; fail closed)"
        return 2
    fi
    local rc=0
    "$_py" -I "$_emc" --kernels "$_emc_kernels" --backend "$_emc_backend" \
        --builder "$_builder" || rc=$?
    return "$rc"
}

# The checker must still bite. Both plants run against an ISOLATED copy of the
# compose file (the live file is never written); each MUST exit non-zero, and
# the unmodified copy MUST exit 0 so a red below is attributable to the plant.
_gate_elf_manifest_selftest() {
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) \
        || { echo "  FAIL    elf selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/builder/docker-gaudi"
    cp "$_builder/docker-gaudi/docker-compose-run.yml" \
        "$tmp/builder/docker-gaudi/docker-compose-run.yml"
    if [ -f "$_builder/docker-gaudi/build_in_container.sh" ]; then
        cp "$_builder/docker-gaudi/build_in_container.sh" \
            "$tmp/builder/docker-gaudi/build_in_container.sh"
    fi
    _emc_run() {
        "$_py" -I "$_emc" --kernels "$_emc_kernels" \
            --backend "$_emc_backend" --builder "$tmp/builder" 2>&1
    }

    # baseline: the unmodified copy passes (so a red below is the plant)
    rc=0; _emc_run > "$tmp/base.out" || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "  OK      unmodified copy passes"
    else
        echo "  FAIL    unmodified copy did not pass (exit $rc); the plant cannot be isolated"
        ok=1
    fi

    # plant (a): drop a read knob's forwarding from every service -> read-but-not-forwarded
    if ! grep -q 'GGML_GAUDI_D6:' \
            "$tmp/builder/docker-gaudi/docker-compose-run.yml"; then
        echo "  FAIL    elf selftest: plant knob GGML_GAUDI_D6 not in compose"
        ok=1
    fi
    grep -v 'GGML_GAUDI_D6:' "$_builder/docker-gaudi/docker-compose-run.yml" \
        > "$tmp/builder/docker-gaudi/docker-compose-run.yml"
    rc=0; _emc_run > "$tmp/miss.out" || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "  OK      a planted missing forwarding fails the checker (exit $rc)"
    else
        echo "  FAIL    a planted missing forwarding still passed"
        ok=1
    fi

    # plant (b): add a forwarded knob nothing reads -> dead knob
    cp "$_builder/docker-gaudi/docker-compose-run.yml" \
        "$tmp/builder/docker-gaudi/docker-compose-run.yml"
    printf '      GGML_GAUDI_DOES_NOT_EXIST: ${GGML_GAUDI_DOES_NOT_EXIST:-}\n' \
        >> "$tmp/builder/docker-gaudi/docker-compose-run.yml"
    rc=0; _emc_run > "$tmp/dead.out" || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "  OK      a planted dead forwarded knob fails the checker (exit $rc)"
    else
        echo "  FAIL    a planted dead forwarded knob still passed"
        ok=1
    fi

    rm -rf "$tmp"
    return "$ok"
}

# ── the 1B gate pin (h1142): structural shape check, card-free ───────────────
#
# 1b_pins.def pins the clean-load 1B cells. The d0 ABSOLUTE is load-clamped
# (h1132/h1139: Q8/Q4 move oppositely under load), so the assertion is the
# Q4/Q8 d0 RATIO; this layer can only validate the pin file's SHAPE (the
# pp1024 pattern), never a run. It enforces: the ratio row reads 0.916 with
# band 0.70 and load<1.0; every d0 absolute row carries load<1.0 (a bare
# absolute re-introduces the clamp); the d512 rows read 67.63 / 66.24; every
# row quotes a record. A moved value with no record is a drift, not a re-pin.
_1b_pin_check() { # <dir> -> 0 pinned-and-consistent, 1 drift
    local dir="$1" pin="$1/1b_pins.def" rc=0
    if [ ! -f "$pin" ]; then
        echo "  FAIL    1B pin file not found: $pin"; return 1
    fi
    local -a _rows=(
        '1B-Q8-d0:110.49' '1B-Q4-d0:101.23' '1B-Q4/Q8-d0:0.916'
        '1B-Q8-d512:67.63' '1B-Q4-d512:66.24')
    local spec arm want row n value band pre record
    for spec in "${_rows[@]}"; do
        arm="${spec%%:*}"; want="${spec##*:}"
        row=$(grep -E "^[[:space:]]*${arm}[[:space:]]*\|" "$pin" || true)
        if [ -z "$row" ]; then
            echo "  FAIL    no $arm row in $pin"; rc=1; continue
        fi
        n=$(printf '%s\n' "$row" | wc -l)
        if [ "$n" -ne 1 ]; then
            echo "  FAIL    $n $arm rows in $pin (want 1)"; rc=1; continue
        fi
        IFS='|' read -r _ value band pre record <<< "$row"
        value=$(printf '%s' "$value"  | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        band=$(printf '%s'  "$band"   | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        pre=$(printf '%s'   "$pre"    | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        record=$(printf '%s' "$record" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        if [ "$value" != "$want" ]; then
            echo "  FAIL    $arm value '$value' != pinned '$want'"; rc=1
        fi
        if [ "$band" != "0.70" ]; then
            echo "  FAIL    $arm band '$band' != measured 0.70"; rc=1
        fi
        if [ "$pre" != "load<1.0" ]; then
            echo "  FAIL    $arm precondition '$pre' != load<1.0 (a d0 absolute without it re-introduces the clamp)"; rc=1
        fi
        if [ -z "$record" ]; then
            echo "  FAIL    $arm row has no record"; rc=1
        fi
    done
    [ "$rc" -eq 0 ] && echo "  OK      1b_pins.def: 5 rows pinned, ratio 0.916 load-gated, d512 67.63/66.24"
    return "$rc"
}

_1b_pin_selftest() { # the 1B pin gate must not be vacuous
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    1B pin selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/base" "$tmp/ratio" "$tmp/moved"

    # baseline: the live def passes (so a red below is attributable to the plant)
    cp "$_builder/docker-gaudi/1b_pins.def" "$tmp/base/1b_pins.def"
    _1b_pin_check "$tmp/base" > "$tmp/base.out" 2>&1 \
        && echo "  OK      unmodified 1b_pins.def passes" \
        || { echo "  FAIL    unmodified 1b_pins.def did not pass"; sed 's/^/    /' "$tmp/base.out"; ok=1; }

    # plant 1: the ratio moved to 1.05 -> MUST fail (the ratio is the assertion)
    sed 's/0\.916/1.05/' "$tmp/base/1b_pins.def" > "$tmp/ratio/1b_pins.def"
    cmp -s "$tmp/base/1b_pins.def" "$tmp/ratio/1b_pins.def" \
        && { echo "  FAIL    1B pin selftest: the ratio plant did not change the file"; ok=1; }
    if _1b_pin_check "$tmp/ratio" > "$tmp/ratio.out" 2>&1; then
        echo "  FAIL    a planted 1.05 ratio still passed the 1B pin"; ok=1
    else
        echo "  OK      a planted 1.05 ratio fails the 1B pin"
    fi

    # plant 2: a value moved (110.49 -> 108.00) with its record removed -> MUST fail
    sed -e 's/110\.49/108.00/' \
        -e 's/^\(1B-Q8-d0[^|]*|[^|]*|[^|]*|[^|]*|\).*$/\1/' \
        "$tmp/base/1b_pins.def" > "$tmp/moved/1b_pins.def"
    cmp -s "$tmp/base/1b_pins.def" "$tmp/moved/1b_pins.def" \
        && { echo "  FAIL    1B pin selftest: the moved-value plant did not change the file"; ok=1; }
    if _1b_pin_check "$tmp/moved" > "$tmp/moved.out" 2>&1; then
        echo "  FAIL    a moved value with no record still passed the 1B pin"; ok=1
    else
        echo "  OK      a moved value with no record fails the 1B pin"
    fi

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "1B PIN SELFTEST FAIL: the 1B pin no longer catches drift"; return 1
    fi
    echo "1B PIN SELFTEST OK: a wrong ratio and a moved no-record value both bite"
    return 0
}

# ── the 16K fill pin (h1159): structural shape check, card-free ──────────────
#
# fill_pins.def pins h1140's pp16384 fill (-t 6): wall 249.0 s, thread-equiv
# 3.76, max busy 6, the two-fill CPU timer 1879168411 us, leader R 0.561, plus
# (h1164) the D4096-LADDER structural row 8.75 +-2.7%. The WALL is the pinned
# assertion (the product quotes it); CPU and thread-equiv are the record. This
# layer validates the def's SHAPE only (never a run): exactly five FILL-16K-
# rows, the D4096-LADDER row on its pinned value/band, every row load-gated
# (load<1.0), every row quoting a record, and the wall row on its exact value +
# band. The card-armed check is docker-gaudi/h1159_fillpin.sh (run by h1156),
# which SKIPs a loaded cell.
_fill_pin_check() { # <dir> -> 0 pinned-and-consistent, 1 drift
    local dir="$1" pin="$1/fill_pins.def" rc=0
    if [ ! -f "$pin" ]; then
        echo "  FAIL    16K fill pin file not found: $pin"; return 1
    fi
    # arm:value:band -- the wall value + band are exact; the rest are the record
    local -a _rows=(
        'FILL-16K-WALL:249.0:2.0'
        'FILL-16K-THREAD-EQUIV:3.76:5.0'
        'FILL-16K-MAX-BUSY:6:exact'
        'FILL-16K-FILL-CPU:1879168411:5.0'
        'FILL-16K-LEADER-R:0.561:10.0')
    local spec arm rest want wband row n value band pre record
    local lrow lvalue lband lpre lrecord
    for spec in "${_rows[@]}"; do
        arm="${spec%%:*}"; rest="${spec#*:}"; want="${rest%%:*}"; wband="${rest##*:}"
        row=$(grep -E "^[[:space:]]*${arm}[[:space:]]*\|" "$pin" || true)
        if [ -z "$row" ]; then
            echo "  FAIL    no $arm row in $pin"; rc=1; continue
        fi
        n=$(printf '%s\n' "$row" | wc -l)
        if [ "$n" -ne 1 ]; then
            echo "  FAIL    $n $arm rows in $pin (want 1)"; rc=1; continue
        fi
        IFS='|' read -r _ value band pre record <<< "$row"
        value=$(printf '%s' "$value"  | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        band=$(printf '%s'  "$band"   | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        pre=$(printf '%s'   "$pre"    | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        record=$(printf '%s' "$record" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        if [ "$value" != "$want" ]; then
            echo "  FAIL    $arm value '$value' != pinned '$want'"; rc=1
        fi
        if [ "$band" != "$wband" ]; then
            echo "  FAIL    $arm band '$band' != pinned '$wband'"; rc=1
        fi
        if [ "$pre" != "load<1.0" ]; then
            echo "  FAIL    $arm precondition '$pre' != load<1.0 (a loaded absolute drifts, h1139/h1142)"; rc=1
        fi
        if [ -z "$record" ]; then
            echo "  FAIL    $arm row has no record"; rc=1
        fi
    done
    # exactly five FILL-16K- data rows -- a dropped or extra FILL-16K- row is drift
    n=$(grep -cE "^[[:space:]]*FILL-16K-" "$pin" || true)
    if [ "$n" -ne 5 ]; then
        echo "  FAIL    $n FILL-16K- rows in $pin (want 5)"; rc=1
    fi
    # the D4096-LADDER structural row (h1164): the widened +-2.7% re-pin the
    # h1156/h1168 drivers apply in code, now declared as a row the gate reads.
    lrow=$(grep -E "^[[:space:]]*D4096-LADDER[[:space:]]*\|" "$pin" || true)
    if [ -z "$lrow" ]; then
        echo "  FAIL    no D4096-LADDER row in $pin"; rc=1
    elif [ "$(printf '%s\n' "$lrow" | wc -l)" -ne 1 ]; then
        echo "  FAIL    $(printf '%s\n' "$lrow" | wc -l) D4096-LADDER rows in $pin (want 1)"; rc=1
    else
        IFS='|' read -r _ lvalue lband lpre lrecord <<< "$lrow"
        lvalue=$(printf '%s'  "$lvalue"  | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        lband=$(printf '%s'   "$lband"   | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        lpre=$(printf '%s'    "$lpre"    | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        lrecord=$(printf '%s' "$lrecord" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        if [ "$lvalue" != "8.75" ]; then
            echo "  FAIL    D4096-LADDER value '$lvalue' != pinned '8.75'"; rc=1
        fi
        if [ "$lband" != "2.7" ]; then
            echo "  FAIL    D4096-LADDER band '$lband' != pinned '2.7'"; rc=1
        fi
        if [ "$lpre" != "load<1.0" ]; then
            echo "  FAIL    D4096-LADDER precondition '$lpre' != load<1.0 (a loaded absolute drifts, h1139/h1142)"; rc=1
        fi
        if [ -z "$lrecord" ]; then
            echo "  FAIL    D4096-LADDER row has no record"; rc=1
        fi
    fi
    [ "$rc" -eq 0 ] && echo "  OK      fill_pins.def: 5 fill rows + D4096-LADDER pinned (wall 249.0 +-2%, ladder 8.75 +-2.7%), every row load-gated"
    return "$rc"
}

_fill_pin_selftest() { # the 16K fill pin gate must not be vacuous
    local tmp ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    16K fill pin selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/base" "$tmp/moved" "$tmp/nopre" "$tmp/lad"

    # baseline: the live def passes (so a red below is attributable to the plant)
    cp "$_builder/docker-gaudi/fill_pins.def" "$tmp/base/fill_pins.def"
    _fill_pin_check "$tmp/base" > "$tmp/base.out" 2>&1 \
        && echo "  OK      unmodified fill_pins.def passes" \
        || { echo "  FAIL    unmodified fill_pins.def did not pass"; sed 's/^/    /' "$tmp/base.out"; ok=1; }

    # plant 1: the WALL value moved 249.0 -> 260.0 -> MUST fail (the wall is the assertion)
    sed '/^FILL-16K-WALL/ s/249\.0/260.0/' "$tmp/base/fill_pins.def" > "$tmp/moved/fill_pins.def"
    cmp -s "$tmp/base/fill_pins.def" "$tmp/moved/fill_pins.def" \
        && { echo "  FAIL    16K fill pin selftest: the wall plant did not change the file"; ok=1; }
    if _fill_pin_check "$tmp/moved" > "$tmp/moved.out" 2>&1; then
        echo "  FAIL    a planted moved wall value still passed the 16K fill pin"; ok=1
    else
        echo "  OK      a planted moved wall value fails the 16K fill pin"
    fi

    # plant 2: the WALL row's precondition removed -> MUST fail (load-gating is required)
    sed '/^FILL-16K-WALL/ s/load<1\.0//' "$tmp/base/fill_pins.def" > "$tmp/nopre/fill_pins.def"
    cmp -s "$tmp/base/fill_pins.def" "$tmp/nopre/fill_pins.def" \
        && { echo "  FAIL    16K fill pin selftest: the precondition plant did not change the file"; ok=1; }
    if _fill_pin_check "$tmp/nopre" > "$tmp/nopre.out" 2>&1; then
        echo "  FAIL    a planted missing precondition still passed the 16K fill pin"; ok=1
    else
        echo "  OK      a planted missing precondition fails the 16K fill pin"
    fi

    # plant 3: the D4096-LADDER value moved 8.75 -> 8.10 -> MUST fail (the row is read)
    sed '/^D4096-LADDER/ s/8\.75/8.10/' "$tmp/base/fill_pins.def" > "$tmp/lad/fill_pins.def"
    cmp -s "$tmp/base/fill_pins.def" "$tmp/lad/fill_pins.def" \
        && { echo "  FAIL    16K fill pin selftest: the d4096 plant did not change the file"; ok=1; }
    if _fill_pin_check "$tmp/lad" > "$tmp/lad.out" 2>&1; then
        echo "  FAIL    a planted moved d4096 value still passed the 16K fill pin"; ok=1
    else
        echo "  OK      a planted moved d4096 value fails the 16K fill pin"
    fi

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "16K FILL PIN SELFTEST FAIL: the fill pin no longer catches drift"; return 1
    fi
    echo "16K FILL PIN SELFTEST OK: a moved wall, a missing precondition, and a moved d4096 all bite"
    return 0
}

# ── h1143: the sim gtests must actually RUN under ctest ──────────────────────
#
# The sim binaries are built only inside the build container (container-local
# build dir; only .o/.tpcasm are copied out to build_gaudi/), so `ctest -R
# 'sim-'` cannot run on the host — there is no CTestTestfile for it here. This
# gate reads the log build_in_container.sh's GAUDI_CTEST block captures
# (build_gaudi/logs/h1143-ctest-sim.log) and refuses:
#   * a log in which ctest matched ZERO sim tests (a --no-tests=error
#     zero-match, or a truncated run with no "out of N" summary), and
#   * a log in which any sim test FAILED (each is printed by ctest name).
# A missing log is "could not run" (exit 2): no --ctest build has produced
# evidence on this tree. Override the path with SIM_CTEST_LOG=<file>.
_sim_ctest_log="${SIM_CTEST_LOG:-$_builder/build_gaudi/logs/h1143-ctest-sim.log}"

_sim_ctest_gate() { # <log> -> 0 all sim tests ran and passed, 1 zero-match/fail, 2 missing log
    local log="$1" summary total failed names
    if [ ! -f "$log" ]; then
        echo "  MISSING sim ctest log: $log"
        echo "          (run: bash docker-gaudi/docker_compose_compile.sh --ctest)"
        return 2
    fi
    if grep -qi 'No tests were found' "$log"; then
        echo "  FAIL    sim ctest matched 0 tests (--no-tests=error)"
        return 1
    fi
    # ctest summary line: "100% tests passed, 0 tests failed out of 45"
    summary=$(grep -E '[0-9]+% tests? passed,[[:space:]]*[0-9]+ tests? failed out of [0-9]+' "$log" | tail -1)
    if [ -z "$summary" ]; then
        echo "  FAIL    sim ctest log has no 'passed/failed out of N' summary (0 matched or truncated)"
        return 1
    fi
    total=$(printf '%s' "$summary" | sed -nE 's/.*out of ([0-9]+).*/\1/p')
    failed=$(printf '%s' "$summary" | sed -nE 's/.* ([0-9]+) tests? failed out of.*/\1/p')
    total=${total:-0}
    failed=${failed:-0}
    if [ "$total" -eq 0 ]; then
        echo "  FAIL    sim ctest summary reports 0 tests (out of 0)"
        return 1
    fi
    if [ "$failed" -ne 0 ]; then
        echo "  FAIL    sim ctest: $failed of $total sim test(s) FAILED:"
        names=$(sed -nE 's/^[[:space:]]*[0-9]+ - (sim-[^ ]+) \(Failed\)$/\1/p' "$log")
        [ -n "$names" ] && printf '          %s\n' $names
        return 1
    fi
    printf '  OK      sim ctest: %s/%s sim tests passed (0 failed)\n' "$total" "$total"
    return 0
}

# The gate must still bite: a 0-match log and a named-failure log must each
# fail (the same zero-match / red states the container can produce), while a
# genuine all-pass log must pass (proving the gate is not always-red).
_sim_ctest_selftest() {
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    sim-ctest selftest: mktemp failed"; return 2; }

    printf 'No tests were found!!!\n' > "$tmp/zero.log"
    rc=0; _sim_ctest_gate "$tmp/zero.log" > "$tmp/zero.out" 2>&1 || rc=$?
    sed 's/^/    /' "$tmp/zero.out" || true
    if [ "$rc" -eq 1 ]; then echo "  OK      a 0-match log fails the gate"
    else echo "  FAIL    a 0-match log did not fail the gate (exit $rc)"; ok=1; fi

    cat > "$tmp/fail.log" <<'LOG'
1/2 Test  #1: sim-add_f32 ......................   Passed    0.01 sec
2/2 Test  #2: sim-gemv_f32 ......................***Failed    0.02 sec

98% tests passed, 1 tests failed out of 2

The following tests FAILED:
	  2 - sim-gemv_f32 (Failed)
LOG
    rc=0; _sim_ctest_gate "$tmp/fail.log" > "$tmp/fail.out" 2>&1 || rc=$?
    sed 's/^/    /' "$tmp/fail.out" || true
    if [ "$rc" -eq 1 ] && grep -q 'sim-gemv_f32' "$tmp/fail.out"; then
        echo "  OK      a failing sim test is named and fails the gate"
    else echo "  FAIL    a failing sim test was not caught by name (exit $rc)"; ok=1; fi

    cat > "$tmp/ok.log" <<'LOG'
1/1 Test  #1: sim-add_f32 ......................   Passed    0.01 sec

100% tests passed, 0 tests failed out of 1
LOG
    rc=0; _sim_ctest_gate "$tmp/ok.log" > "$tmp/ok.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then echo "  OK      an all-pass log passes the gate"
    else echo "  FAIL    an all-pass log did not pass the gate (exit $rc)"; ok=1; fi

    rm -rf "$tmp"
    return "$ok"
}

# ── h1243: the staged spill reports (the REAL spill gate, re-run card-free) ───
#
# check_spill_counts.cmake is the spill gate itself: build_in_container.sh runs
# it as a POST_BUILD of the kernel glue (under set -e, so a red one ends the
# build at `cmake --build`) and, since h1243, as the ctest `spill_gate` in the
# h354 block. The copy-out (rsync, never --delete) then stages every
# *.spill.txt into build_gaudi/kernels, where a report nothing gated any more
# sits beside the shipped ones: a hand-built probe copied in, an unregistered
# ELF, a build whose gate did not run. h1234 found 13 of them OVER budget
# there and nothing card-free read them. This row re-runs the SAME script with
# the SAME budgets over the staged reports, so an over-budget report in the
# staged tree fails here whatever wrote it (the h251 trap: the wrapper's exit
# code alone is not evidence). Exit 2 = could not run (no cmake, no script, no
# staged report from this tree) -- never a silent pass. Override the directory
# with SPILL_REPORT_DIR=<dir>.
_spill_report_dir="${SPILL_REPORT_DIR:-$_builder/build_gaudi/kernels}"
_spill_check="$_dev/ggml/src/ggml-gaudi/kernels/check_spill_counts.cmake"
_spill_budgets="$_dev/ggml/src/ggml-gaudi/kernels/spill_budgets.cmake"

_staged_spill_gate() { # <report dir> -> 0 within budget, 1 over budget, 2 could not run
    local dir="$1" rc=0 out
    if ! command -v cmake >/dev/null 2>&1; then
        echo "  MISSING cmake on PATH (check_spill_counts.cmake is a cmake -P script)"
        return 2
    fi
    if [ ! -f "$_spill_check" ] || [ ! -f "$_spill_budgets" ]; then
        echo "  MISSING $_spill_check or $_spill_budgets"
        return 2
    fi
    if [ ! -d "$dir" ] || ! ls "$dir"/*.spill.txt >/dev/null 2>&1; then
        echo "  MISSING staged spill reports: $dir/*.spill.txt"
        echo "          (run: bash docker-gaudi/docker_compose_compile.sh --ctest)"
        return 2
    fi
    out=$(cmake -DBUILD_DIR="$dir" -DBUDGETS="$_spill_budgets" -P "$_spill_check" 2>&1) || rc=$?
    if [ "$rc" -eq 0 ]; then
        printf '  OK      staged spill reports: %s\n' \
            "$(printf '%s\n' "$out" | sed -nE 's/^.*check_spill_counts: ([0-9]+ objects within budget).*$/\1/p' | tail -1)"
        return 0
    fi
    if printf '%s\n' "$out" | grep -q 'objects over budget'; then
        echo "  FAIL    staged spill reports over budget (check_spill_counts.cmake rc=$rc):"
        printf '%s\n' "$out" | grep -E 'check_spill_counts: [A-Za-z0-9_]+: ' | sed 's/^/          /'
        return 1
    fi
    # a FATAL that is not a budget verdict (no reports, a report without
    # 'SLM used', a bad budget row) -- the gate could not run
    printf '  FAIL    check_spill_counts.cmake could not give a verdict (rc=%s):\n' "$rc"
    printf '%s\n' "$out" | sed 's/^/          /'
    return 2
}

# The gate must still bite: one stale artefact re-created in a SCRATCH COPY of
# the staged reports (the live dir is never written) MUST fail by name, the
# unmodified copy MUST pass (so the red is the plant, not the tree), and an
# empty dir MUST be "could not run" (2), never a pass.
_staged_spill_selftest() {
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) \
        || { echo "  FAIL    staged-spill selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/copy" "$tmp/plant" "$tmp/empty"
    cp "$_spill_report_dir"/*.spill.txt "$tmp/copy/" 2>/dev/null

    # baseline: the scratch copy passes
    rc=0; _staged_spill_gate "$tmp/copy" > "$tmp/base.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "  OK      unmodified scratch copy of the staged reports passes"
    else
        echo "  FAIL    unmodified scratch copy did not pass (exit $rc); the plant cannot be isolated"
        sed 's/^/    /' "$tmp/base.out"; ok=1
    fi

    # the plant: h1066's gemv_q4_0_blk128look report, verbatim -- one of the 13
    # stale over-budget reports h1243 deleted from build_gaudi/kernels (41
    # printed VRF / 512 B VLM, no budget row, no source, no manifest entry)
    cp "$tmp/copy"/*.spill.txt "$tmp/plant/"
    cat > "$tmp/plant/gemv_q4_0_blk128look_gaudi2.spill.txt" <<'STALE'
SLM used: 0 bytes
Spill SLM used: 0 bytes
VLM used: 0 bytes
Spill VLM used: gemv_q4_0_blk128look_gaudi2.c: 512 bytes
41 VRF registers used: %V0 %V1 %V2 %V3 %V4 %V5 %V6 %V7 %V8 %V9 %V10 %V11 %V12 %V13 %V14 %V15 %V16 %V17 %V18 %V19 %V20 %V21 %V22 %V23 %V24 %V25 %V26 %V27 %V28 %V29 %V30 %V31 %V32 %V33 %V34 %V35 %V36 %V37 %V38 %V39 %V_LANE_ID_8
14 SRF registers used: %S0 %S1 %S2 %S3 %S4 %S5 %S6 %S7 %S8 %S9 %S32 %S33 %S34 %S35
2 SPRF registers used: %SPRF_TRUE %SP1
18 IRF registers used: %I0 %I1 %I2 %I3 %I4 %I5 %I6 %I7 %I8 %I9 %I10 %I11 %I12 %I13 %I14 %I15 %I16 %I17
2 ADRF registers used: %AD0 %AD1
STALE
    rc=0; _staged_spill_gate "$tmp/plant" > "$tmp/plant.out" 2>&1 || rc=$?
    sed 's/^/    /' "$tmp/plant.out"
    if [ "$rc" -eq 1 ] && grep -q 'gemv_q4_0_blk128look' "$tmp/plant.out"; then
        echo "  OK      a re-created stale over-budget report fails the gate by name"
    else
        echo "  FAIL    the re-created stale report did not fail the gate by name (exit $rc)"; ok=1
    fi

    # a dir with no reports is "could not run" (2), never a silent pass
    rc=0; _staged_spill_gate "$tmp/empty" > "$tmp/empty.out" 2>&1 || rc=$?
    if [ "$rc" -eq 2 ]; then
        echo "  OK      a report dir with no reports exits 2 (could not run, not a pass)"
    else
        echo "  FAIL    an empty report dir exited $rc (expected 2)"; ok=1
    fi

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "STAGED SPILL SELFTEST FAIL: the staged-spill row no longer bites"
        return 1
    fi
    echo "STAGED SPILL SELFTEST OK: a re-created stale report fails by name; an empty dir is not a pass"
    return 0
}

# ── the pre-card decode gate (h1167): the decode analogue of the Amdahl gate ──
#
# decode_gate.py reads the ladder from the single source docker-gaudi/
# ladder_pins.def (h1175: the 27B tg128 cells at -d 0/4096/16384 plus the
# -nkvo 0 d0 cell, re-pinned at h1204 21fab865e) and a few rev-cited record
# constants (h1146 ordering, L10 host residual) and emits PROCEED/CLOSE for the
# five decode hypotheses A-E, then the round's decode queue. NO model, NO card,
# NO build. The gate row pins the queue the current numbers produce; a moved
# ladder that flips a verdict (e.g. a flat d16384 cell closes the depth
# campaign) must fail the row.
#
# E flipped PROCEED->CLOSE at h1204: the GDN default (CLAIM_DELTA + ATTN_D256
# behind the decode shape gate) makes -nkvo 0 d0 (14.64) FASTER than -nkvo 1
# (14.31), so the kv-regime penalty E was built on (nkvo0 39% slower) inverted.
#
# Fail closed: a missing log, a log without the expected rev marker, a ladder
# cell outside its pin band, or a missing/malformed ladder_pins.def is exit 2 --
# never a silent pass. The gate that reads the campaigns' own logs must not
# drift with them (h1159).
_dg="$_builder/docker-gaudi/tools/decode_gate.py"
_dg_def="$_builder/docker-gaudi/ladder_pins.def"
_dg_log="$_builder/run_logs/gaudi/device/bash_h1204_gate.sh.0b5cfca6f.log"

_decode_gate() { # the live queue the current inputs produce
    local out rc=0 want ok=0
    if [ ! -f "$_dg" ]; then
        echo "  MISSING decode_gate.py: $_dg"; return 2
    fi
    out=$("$_py" -I "$_dg" 2>&1) || rc=$?
    printf '%s\n' "$out" | grep -E 'inputs:|VERDICT' | sed 's/^/    /' || true
    if [ "$rc" -ne 0 ]; then
        echo "  FAIL    decode_gate exited $rc (missing/drift/unattested input)"
        return 1
    fi
    # The pinned decode queue: A/B/C CLOSE (floored), D PROCEED (material,
    # unmeasured), E CLOSE (h1204 inverted the nkvo penalty). A number that
    # flips one of these changes which campaign gets a lane -- that is drift,
    # and it fails here.
    for want in 'A CLOSE' 'B CLOSE' 'C CLOSE' 'D PROCEED' 'E CLOSE'; do
        if ! printf '%s\n' "$out" | grep -qE "VERDICT ${want}([[:space:]]|$)"; then
            echo "  FAIL    decode gate: expected 'VERDICT ${want}'"
            ok=1
        fi
    done
    [ "$ok" -eq 0 ] && echo "  OK      decode queue: A/B/C CLOSE, D PROCEED, E CLOSE (card-free; E flipped at h1204)"
    return "$ok"
}

# The gate must still bite. Three plants: (1) a moved ladder cell MUST fail
# closed (exit 2 input drift), (2) a flat ladder MUST flip D to CLOSE -- the
# verdict math is not vacuous, (3) a missing log MUST exit 2 (never a pass).
_decode_gate_selftest() {
    local tmp rc ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    decode gate selftest: mktemp failed"; return 2; }
    if [ ! -f "$_dg_log" ]; then
        echo "  FAIL    decode gate selftest: live log not found: $_dg_log"
        rm -rf "$tmp"; return 2
    fi

    # baseline: the unmodified log passes (so a red below is attributable to the plant)
    rc=0; "$_py" -I "$_dg" > "$tmp/base.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'VERDICT D PROCEED' "$tmp/base.out"; then
        echo "  OK      unmodified log passes (D PROCEED)"
    else
        echo "  FAIL    unmodified log did not pass"; sed 's/^/    /' "$tmp/base.out"; ok=1
    fi

    # plant 1: the d16384 cell moved 3.40 -> 13.00 (a flat-ish depth) -> exit 2
    sed 's/3\.40/13.00/' "$_dg_log" > "$tmp/plant.log"
    cmp -s "$_dg_log" "$tmp/plant.log" \
        && { echo "  FAIL    decode gate selftest: the ladder plant did not change the log"; ok=1; }
    rc=0; "$_py" -I "$_dg" --log "$tmp/plant.log" > "$tmp/p1.out" 2>&1 || rc=$?
    if [ "$rc" -eq 2 ]; then
        echo "  OK      a moved ladder cell fails closed (exit 2)"
    else
        echo "  FAIL    a moved ladder cell did not fail closed (exit $rc)"; ok=1
    fi

    # plant 2: a flat ladder via --ladder MUST flip D to CLOSE (math not vacuous)
    rc=0; "$_py" -I "$_dg" --ladder 13.6,13.5,13.4 --nk0 13.5 --no-pin \
        > "$tmp/p2.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'VERDICT D CLOSE' "$tmp/p2.out"; then
        echo "  OK      a flat ladder flips D to CLOSE (verdict is computed, not editorial)"
    else
        echo "  FAIL    a flat ladder did not flip D to CLOSE (exit $rc)"
        sed 's/^/    /' "$tmp/p2.out"; ok=1
    fi

    # plant 3: a missing log MUST exit 2 with a named reason
    rc=0; "$_py" -I "$_dg" --log "$tmp/absent.log" > "$tmp/p3.out" 2>&1 || rc=$?
    if [ "$rc" -eq 2 ] && grep -qi 'missing input' "$tmp/p3.out"; then
        echo "  OK      a missing log exits 2 with a named reason"
    else
        echo "  FAIL    a missing log did not exit 2 with a named reason (exit $rc)"; ok=1
    fi

    # plant 4 (h1175): the ladder def is the source -- move a value in a COPY of
    # ladder_pins.def (d16384 3.40 -> 13.00) -> the gate must fail closed against
    # its attested log (exit 2). Unmodified def already passes (baseline above).
    if [ ! -f "$_dg_def" ]; then
        echo "  FAIL    decode gate selftest: ladder def not found: $_dg_def"; ok=1
    else
        sed 's/3\.40/13.00/' "$_dg_def" > "$tmp/def"
        cmp -s "$_dg_def" "$tmp/def" \
            && { echo "  FAIL    decode gate selftest: the def plant did not change the file"; ok=1; }
        rc=0; "$_py" -I "$_dg" --def "$tmp/def" > "$tmp/p4.out" 2>&1 || rc=$?
        if [ "$rc" -eq 2 ]; then
            echo "  OK      a moved ladder-def value fails closed (the def is the source)"
        else
            echo "  FAIL    a moved ladder-def value did not fail closed (exit $rc)"; ok=1
        fi
    fi

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "DECODE GATE SELFTEST FAIL: the decode gate no longer bites"; return 1
    fi
    echo "DECODE GATE SELFTEST OK: a moved cell, a flat ladder, a missing log, and a moved def all bite"
    return 0
}

# ── h1270: the decode guard (census + tg64 + text, ONE exit code) ────────────
#
# The guard chains launch_census.py (no ORIGINAL blk128 body at n_tok==1),
# ship_gate_eval.py's tg64 band and cli_text_diff.py, and returns one code
# (0 PASS / 1 FAIL / 2 NOT MEASURED / 3 ORIGINAL body). This step always runs
# its six-row selftest (6/6 pins the one-character text plant at exit 1, the
# census plant at 3, a missing row at 2, MOCK at 1), repeats the text plant on
# a temp copy HERE so a guard gone quiet cannot pass, and, when run_logs holds
# the flagless 1B/27B pair, runs the real triple with --mode equal (the flip is
# neutral on the 27B). A missing pair is NOT MEASURED, never a pass.
_decode_guard() {
    local g="$_builder/docker-gaudi/tools/decode_guard.sh"
    local L="$_builder/run_logs/gaudi/device" rc=0 out prc=0 tmp
    local T1="$L/h1250_flagless_1b_stderr.c16ecb4711.log"
    local B1="$L/h1249_base_1b.430216faf6.log"
    local C1="$L/h1250_flagless_bench1b.c16ecb4711.log"
    local X1="$L/h1249_text_xp.6811c6316b.log"
    local X2="$L/h1249_text_default.6811c6316b.log"
    local T27="$L/h1250_flagless_27b_stderr.c16ecb4711.log"
    local B27="$L/h1249_base_27b.430216faf6.log"
    local C27="$L/h1250_bench_27B_all.fd17540b94.log"
    local Y1="$L/h1237_i4_cli_def.ebcf9fa8d1.log"
    local Y2="$L/h1237_i4_cli_xr.ebcf9fa8d1.log"
    [ -f "$g" ] || { echo "  FAIL    decode_guard.sh not found: $g"; return 1; }

    rc=0; out="$(bash "$g" --selftest --logs "$L" 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ] || ! printf '%s\n' "$out" | grep -q 'selftest: PASS (6/6 rows'; then
        printf '%s\n' "$out" | tail -8 | sed 's/^/    /'
        echo "  FAIL    decode_guard selftest did not print 'selftest: PASS (6/6 rows' (exit $rc)"
        return 1
    fi

    if [ -f "$T1" ] && [ -f "$B1" ] && [ -f "$C1" ] && [ -f "$X1" ] && [ -f "$X2" ]; then
        tmp="$(mktemp -d "${TMPDIR:-/tmp}/decode_guard_plant.XXXXXX")" || { echo "  FAIL    mktemp failed"; return 2; }
        cp "$X2" "$tmp/cli_plant.log"
        sed -i 's/Paris\./Parsi./' "$tmp/cli_plant.log"
        prc=0; bash "$g" --logs "$L" --trace "$T1" --bench "$B1,$C1" --cli "$X1,$tmp/cli_plant.log" >/dev/null 2>&1 || prc=$?
        rm -rf "$tmp"
        if [ "$prc" -ne 1 ]; then
            echo "  FAIL    a one-character text plant did not exit 1 (exit $prc) -- the guard is vacuous"
            return 1
        fi
    else
        echo "  NOTE    no flagless 1B fixture pair: the text plant and the real run are NOT MEASURED"
        return 0
    fi

    if [ -f "$T27" ] && [ -f "$B27" ] && [ -f "$C27" ] && [ -f "$Y1" ] && [ -f "$Y2" ]; then
        rc=0
        out="$(bash "$g" --logs "$L" --mode equal \
            --trace "$T27" --trace "$T1" \
            --bench "$B27,$C27" --bench "$B1,$C1" \
            --cli "$Y1,$Y2" --cli "$X1,$X2" 2>&1)" || rc=$?
        if [ "$rc" -ne 0 ]; then
            printf '%s\n' "$out" | tail -8 | sed 's/^/    /'
            echo "  FAIL    decode_guard on the flagless 1B/27B pair exited $rc"
            return "$rc"
        fi
        echo "  OK      decode_guard: selftest 6/6, one-character text plant exits 1, 1B/27B flagless pair PASS"
    else
        echo "  OK      decode_guard: selftest 6/6, one-character text plant exits 1 (27B pair absent: NOT MEASURED)"
    fi
    return 0
}

# ── h1280: the retired-selector gate (zero live passes of a retired selector) ─
#
# The stage-probe body selector (`shuf|bias|xdrow`, single source
# ggml/src/ggml-gaudi/tests/stage-probe-selector.h) is the truth: empty, `stage`,
# `half`, and any staged number are REFUSED (retired at h1265). tools/
# retired_selector_check.py flags a live *pass* -- a token assigned in the
# environment of a stage_probe/spmu_probe call or wired in through a run helper --
# and never a comment or a kernel-name census list. This step runs it on the real
# tree, its three-plant selftest, and repeats a `run half 10 10` plant and a
# `GAUDI_STAGE_BODY=stage` plant on temp copies HERE, so a checker gone quiet
# fails the build instead of passing it forever.
_retired_selector() {
    local c="$_builder/docker-gaudi/tools/retired_selector_check.py" rc=0 out
    [ -f "$c" ] || { echo "  FAIL    retired_selector_check.py not found: $c"; return 2; }
    rc=0; out="$("$_py" -I "$c" --root "$_builder/docker-gaudi" 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ]; then
        printf '%s\n' "$out" | tail -12 | sed 's/^/    /'
        echo "  FAIL    retired_selector_check on the real tree exited $rc (a live retired-selector pass)"
        return 1
    fi
    rc=0; out="$("$_py" -I "$c" --selftest 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ] || ! printf '%s\n' "$out" | grep -q 'selftest: PASS'; then
        printf '%s\n' "$out" | tail -8 | sed 's/^/    /'
        echo "  FAIL    retired_selector_check --selftest exited $rc (the gate is vacuous)"
        return 1
    fi
    echo "  OK      retired_selector_check: 0 live passes, the three plants bite, the census list is a mention"
    return 0
}

_retired_selector_selftest() { # two literal plants on temp copies MUST exit 1, the census MUST pass
    local c="$_builder/docker-gaudi/tools/retired_selector_check.py" tmp rc
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/retired_sel_plant.XXXXXX")" \
        || { echo "  FAIL    retired-selector selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/run" "$tmp/lit" "$tmp/census"
    {
        printf '#!/bin/bash\nrun() { # body parts mask\n    local body=$1 parts=$2 mask=$3\n'
        printf '    env GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" GAUDI_STAGE_PARTS="$parts" \\\n'
        printf '        ./gaudi-bringup stage_probe\n}\nrun half 10 10\n'
    } > "$tmp/run/driver.sh"
    printf '#!/bin/bash\nenv GAUDI_STAGE=4 GAUDI_STAGE_BODY=%s ./gaudi-bringup stage_probe\n' stage > "$tmp/lit/driver.sh"
    printf '#!/bin/bash\nfor n in blk128shuf_rot blk128half blk128bias; do echo "$n"; done\n' > "$tmp/census/driver.sh"
    rc=0; "$_py" -I "$c" --root "$tmp/run" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -ne 1 ]; then
        rm -rf "$tmp"; echo "  FAIL    a planted 'run half 10 10' did not exit 1 (exit $rc) -- the gate is vacuous"; return 1
    fi
    rc=0; "$_py" -I "$c" --root "$tmp/lit" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -ne 1 ]; then
        rm -rf "$tmp"; echo "  FAIL    a planted 'stage' body did not exit 1 (exit $rc)"; return 1
    fi
    rc=0; "$_py" -I "$c" --root "$tmp/census" >/dev/null 2>&1 || rc=$?
    rm -rf "$tmp"
    if [ "$rc" -ne 0 ]; then
        echo "  FAIL    the kernel-name census list was flagged (exit $rc); a mention is not a pass"; return 1
    fi
    echo "  OK      retired-selector selftest: run half -> 1, a 'stage' body -> 1, census -> 0"
    return 0
}

# ── h1278: the kernel budget census (row <-> measured, both ways) ───────────
# check_spill_counts iterates the built *.spill.txt (never the rows) and
# check_word_counts iterates the rows (never the objects), so the two gates do
# not police each other's table. budget_census.py joins them: every spill/word
# row names a live object and is not TIGHTER than its measured report, and every
# manifest object is at/below the default 40/0/0 or has a row. A row looser than
# measured is a WARN (remove the headroom); a row tighter than measured, a stale
# report (older than its object), or a row naming no object is FATAL. This step
# runs it over the staged build_gaudi/kernels the spill gate already reads, plus
# a two-plant selftest, so a census gone quiet fails the build.
_budget_census() { # -> 0 clean (looser WARN), 1 a fatal row, 2 could not run
    local c="$_builder/docker-gaudi/tools/budget_census.py" rc=0 out
    local kdir="${BUDGET_CENSUS_DIR:-$_builder/build_gaudi/kernels}"
    [ -f "$c" ] || { echo "  FAIL    budget_census.py not found: $c"; return 2; }
    if [ ! -d "$kdir" ] || ! ls "$kdir"/*.spill.txt >/dev/null 2>&1; then
        echo "  MISSING staged kernel reports: $kdir/*.spill.txt"
        echo "          (run: bash docker-gaudi/docker_compose_compile.sh --ctest)"
        return 2
    fi
    rc=0; out="$("$_py" -I "$c" --dev "$_dev" --kernels "$kdir" --allow-sim-only 2>&1)" || rc=$?
    if [ "$rc" -eq 0 ]; then
        printf '%s\n' "$out" | grep -E '^(spill rows=|object-side:|VERDICT:)' | sed 's/^/  OK      budget_census: /'
        return 0
    fi
    if [ "$rc" -eq 1 ]; then
        printf '%s\n' "$out" | grep -E '^(SPILL |WORD |UNCLASSIFIED )' | grep -E 'tighter|STALE|NO OBJECT' | sed 's/^/          /'
        printf '%s\n' "$out" | grep -E '^(spill rows=|VERDICT:)' | sed 's/^/          /'
        echo "  FAIL    budget_census: a row is tighter than measured, stale, or names no object"
        return 1
    fi
    printf '%s\n' "$out" | sed 's/^/          /'
    echo "  FAIL    budget_census could not run (rc=$rc)"
    return 2
}

# The census must still bite: a fresh row passes, a report older than its object
# is STALE, and a row naming no built object is NO OBJECT -- each on a temp copy,
# the real tables never written.
_budget_census_selftest() {
    local c="$_builder/docker-gaudi/tools/budget_census.py" tmp rc ok=0
    local mf="$_dev/ggml/src/ggml-gaudi/kernels/elf_manifest.cmake"
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/budget_census.XXXXXX")" \
        || { echo "  FAIL    budget-census selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/k" "$tmp/stale"
    printf 'SLM used: 0 bytes\nSpill SLM used: 0 bytes\nVLM used: 0 bytes\nSpill VLM used: add_f32_gaudi2.c: 0 bytes\n20 VRF registers used\n' > "$tmp/k/add_f32_gaudi2.spill.txt"
    : > "$tmp/k/add_f32_gaudi2.o"
    printf 'set(SPILL_BUDGETS\n    "add_f32 20 0 0"\n)\n' > "$tmp/spill.cmake"
    printf 'set(WORD_BUDGETS)\n' > "$tmp/word.cmake"

    rc=0; "$_py" -I "$c" --manifest "$mf" --spill-budgets "$tmp/spill.cmake" \
        --word-budgets "$tmp/word.cmake" --kernels "$tmp/k" > "$tmp/ctl.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "  OK      budget-census selftest: a fresh report at its budget passes"
    else
        echo "  FAIL    budget-census selftest: the control did not pass (exit $rc)"; sed 's/^/    /' "$tmp/ctl.out"; ok=1
    fi

    cp "$tmp/k/add_f32_gaudi2.spill.txt" "$tmp/stale/"
    : > "$tmp/stale/add_f32_gaudi2.o"
    touch -t 200001010000 "$tmp/stale/add_f32_gaudi2.spill.txt"
    rc=0; "$_py" -I "$c" --manifest "$mf" --spill-budgets "$tmp/spill.cmake" \
        --word-budgets "$tmp/word.cmake" --kernels "$tmp/stale" > "$tmp/stale.out" 2>&1 || rc=$?
    if [ "$rc" -eq 1 ] && grep -q 'STALE' "$tmp/stale.out"; then
        echo "  OK      budget-census selftest: a report older than its object is STALE (exit 1)"
    else
        echo "  FAIL    budget-census selftest: a stale report did not exit 1/STALE (exit $rc)"; sed 's/^/    /' "$tmp/stale.out"; ok=1
    fi

    printf 'set(SPILL_BUDGETS\n    "stage5_blk128 10 0 0"\n)\n' > "$tmp/missing.cmake"
    rc=0; "$_py" -I "$c" --manifest "$mf" --spill-budgets "$tmp/missing.cmake" \
        --word-budgets "$tmp/word.cmake" --kernels "$tmp/k" > "$tmp/missing.out" 2>&1 || rc=$?
    if [ "$rc" -eq 1 ] && grep -q 'NO OBJECT' "$tmp/missing.out"; then
        echo "  OK      budget-census selftest: a row naming no object is NO OBJECT (exit 1)"
    else
        echo "  FAIL    budget-census selftest: a missing object did not exit 1/NO OBJECT (exit $rc)"; sed 's/^/    /' "$tmp/missing.out"; ok=1
    fi
    rm -rf "$tmp"
    return "$ok"
}

_status=0
echo "== gate: probe registry =="
"$_py" -I "$_check" --dev "$_dev" --builder "$_builder" || _status=$?
if [ "$_status" -eq 0 ]; then
    echo "== gate: probe registry self-test =="
    "$_py" -I "$_check" --dev "$_dev" --builder "$_builder" --selftest || _status=$?
fi

echo "== gate: p1_race recipe-flag self-test =="
_p1="$_builder/docker-gaudi/p1_race.sh"
if [ ! -f "$_p1" ]; then
    echo "check_gates: $_p1 not found"
    [ "$_status" -ne 0 ] || _status=2
else
    bash "$_p1" --selftest || _status=$?
fi

echo "== gate: check_recipe regime preflight self-test =="
_cr="$_builder/docker-gaudi/check_recipe.sh"
if [ ! -f "$_cr" ]; then
    echo "check_gates: $_cr not found"
    [ "$_status" -ne 0 ] || _status=2
else
    bash "$_cr" --selftest || _status=$?
fi

echo "== gate: pp1024 known-failure pin =="
if _pin_check "$_builder/docker-gaudi"; then
    echo "== gate: pp1024 pin self-test =="
    _pin_selftest || _status=$?
else
    _status=1
fi

echo "== gate: device anchors =="
_grc=0
_gate_device || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: device instrument self-test (planted windows) =="
    _gate_device_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: prefill curve =="
_grc=0
_curve || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: prefill curve self-test (planted point) =="
    _gate_curve_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: exact rung (absolute bar) =="
_exact_src="$_dev/ggml/src/ggml-gaudi/tests/test-gaudi-exact-device.cpp"
_grc=0
_exact_test "$_exact_src" || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: exact rung self-test (planted old assert) =="
    _gate_exact_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: elf manifest registration (P9 env allowlists) =="
_grc=0
_gate_elf_manifest || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: elf manifest self-test (planted drift) =="
    _gate_elf_manifest_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: 1B gate pin (h1142 shape) =="
_grc=0
_1b_pin_check "$_builder/docker-gaudi" || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: 1B gate pin self-test (planted wrong ratio + moved value) =="
    _1b_pin_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: 16K fill pin (h1159 shape) =="
_grc=0
_fill_pin_check "$_builder/docker-gaudi" || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: 16K fill pin self-test (planted moved wall, missing precondition, moved d4096) =="
    _fill_pin_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: sim gtests under ctest (h1143) =="
_grc=0
_sim_ctest_gate "$_sim_ctest_log" || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: sim ctest gate self-test (planted 0-match + failing log) =="
    _sim_ctest_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: staged spill reports within budget (h1243: the real spill gate, re-run) =="
_grc=0
_staged_spill_gate "$_spill_report_dir" || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: staged spill self-test (re-created stale report + empty dir) =="
    _staged_spill_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: pre-card decode gate (h1167: the decode queue) =="
_grc=0
_decode_gate || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: decode gate self-test (planted drift + flat ladder + missing log) =="
    _decode_gate_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: decode guard (census + tg64 + text, one exit code; h1270) =="
_grc=0
_decode_guard || _grc=$?
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: kernel budget census (row <-> measured, both ways; h1278) =="
_grc=0
_budget_census || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: kernel budget census self-test (stale report + missing object) =="
    _budget_census_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

echo "== gate: retired-selector check (h1280: zero live passes of a retired selector) =="
_grc=0
_retired_selector || _grc=$?
if [ "$_grc" -eq 0 ]; then
    echo "== gate: retired-selector plant self-test (run half + a 'stage' body + census mention) =="
    _retired_selector_selftest || _grc=$?
fi
[ "$_grc" -eq 0 ] || _status="$_grc"

if [ "$_status" -ne 0 ]; then
    echo "check_gates: FAILED (exit $_status)"
    exit "$_status"
fi
echo "check_gates: all gate(s) passed"
