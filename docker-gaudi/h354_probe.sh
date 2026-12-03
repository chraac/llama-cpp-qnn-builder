#!/bin/bash
# h354 -- shipped-default coverage: the 14 mock handlers, the 17 VLM gates and
# the stub guard. Card-free. One backend build, then the gates are read from the
# container's own logs.
#
#   bash docker-gaudi/h354_probe.sh build     # one compose build (runs --ctest)
#   bash docker-gaudi/h354_probe.sh harvest   # copy + judge the gate logs
#   bash docker-gaudi/h354_probe.sh all       # build then harvest (default)
#
# The build runs docker_compose_compile.sh; build_in_container.sh itself runs
# the ctest block, records every new vlm_pair target (.vlm-ok) and runs the
# direct-dispatch stub guard (14 handled names + the unknown-name canary).
# Their logs land in build_gaudi/logs/; `harvest` copies them to
# run_logs/gaudi/device/h354_* and prints the verdict.
#
# The wrapper's exit code is unreliable (it prints "All succeeded" even when a
# gate is red); this script greps the build log for `ninja: build stopped` and
# `exited with code`, and checks build_rev.txt.
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_BUILDER="$(cd "$_script_dir/.." && pwd)"
_DEV="${H354_DEV_DIR:-$_BUILDER/../llama.cpp}"
_OUT="$_BUILDER/build_gaudi"
_LOGD="$_BUILDER/run_logs/gaudi/device"
_EXPECT_REV="${H354_REV:-2f770f19b}"
ARM="${1:-all}"

case "$ARM" in
    all|build|harvest) ;;
    *) echo "usage: h354_probe.sh <build|harvest|all>"; exit 2 ;;
esac

mkdir -p "$_LOGD"

run_build() {
    echo "=== h354 build: repo=$_DEV out=$_OUT rev=$_EXPECT_REV ==="
    local blog="$_LOGD/h354_build.log"
    bash "$_script_dir/docker_compose_compile.sh" --ctest \
         --repo-dir "$_DEV" --output "$_OUT" 2>&1 | tee "$blog"
    local rc=${PIPESTATUS[0]}
    echo "[h354] compose wrapper rc=$rc (unreliable; the log is judged below)"
    local bad=0
    if grep -q 'ninja: build stopped' "$blog"; then
        echo "[h354] FAIL: 'ninja: build stopped' in the build log"
        bad=1
    fi
    if grep -qE 'exited with code [1-9]' "$blog"; then
        echo "[h354] FAIL: a container command exited nonzero (see above)"
        bad=1
    fi
    local rev
    rev=$(cat "$_OUT/build_rev.txt" 2>/dev/null || echo MISSING)
    echo "[h354] build_rev.txt=$rev (want $_EXPECT_REV)"
    if [ "$rev" != "$_EXPECT_REV" ]; then
        echo "[h354] FAIL: build_rev.txt does not match the dev tip"
        bad=1
    fi
    return $bad
}

harvest() {
    echo "=== h354 harvest: $_OUT/logs -> $_LOGD ==="
    local bad=0
    for f in h354-ctest.log h354-vlm-gates.log h354-stub-guard.log; do
        if [ -f "$_OUT/logs/$f" ]; then
            cp -f "$_OUT/logs/$f" "$_LOGD/$(echo "$f" | tr '-' '_')"
            echo "[h354] copied $f"
        else
            echo "[h354] FAIL: missing $_OUT/logs/$f"
            bad=1
        fi
    done
    local ctest_log="$_LOGD/h354_ctest.log"
    local vlm_log="$_LOGD/h354_vlm_gates.log"
    local guard_log="$_LOGD/h354_stub_guard.log"

    echo "=== the ctest block (want 7/7: the six h354 rows + spill_gate, h1243) ==="
    if [ -f "$ctest_log" ]; then
        sed -n '/Test project/,$p' "$ctest_log" | tail -n 20
        local n
        n=$(grep -cE '^ *[0-9]+/[0-9]+ Test +#.*Passed' "$ctest_log")
        echo "[h354] passed tests read from the ctest block: $n"
        grep -q '100% tests passed, 0 tests failed out of 7' "$ctest_log" || { echo "[h354] FAIL: ctest is not 7/7"; bad=1; }
    else
        bad=1
    fi

    echo "=== the seventeen new vlm_pair gate targets ==="
    if [ -f "$vlm_log" ]; then
        grep -c 'h354: PASS .*_vlm_check' "$vlm_log" | sed 's/^/[h354] vlm gates passed: /'
        grep -q 'h354: FAIL' "$vlm_log" && { echo "[h354] FAIL: a vlm gate target is missing"; bad=1; }
    else
        bad=1
    fi

    echo "=== the stub guard ==="
    if [ -f "$guard_log" ]; then
        grep -E '\[H354 GUARD\]' "$guard_log" || true
        grep -q 'gaudi-mock: no CPU compute for kernel ggml_h354_canary' "$guard_log" \
            && echo "[h354] PASS: canary warned" \
            || { echo "[h354] FAIL: canary did not warn"; bad=1; }
        grep -qE '\[H354 GUARD\] kernel=ggml_h354_canary .*mismatches=[1-9][0-9]*/[0-9]+ -> FAIL' "$guard_log" \
            && echo "[h354] PASS: canary output N/N -> FAIL" \
            || { echo "[h354] FAIL: canary is not an N/N mismatch"; bad=1; }
        grep -q 'h354: stub guard GREEN' "$_LOGD/h354_build.log" \
            && echo "[h354] PASS: build log reports the stub guard GREEN" \
            || { echo "[h354] (note: build log line not found in the copy)"; }
    else
        bad=1
    fi

    if [ "$bad" -eq 0 ]; then
        echo "=== h354: PASS (ctest 7/7, 17 vlm gates, guard green + canary red) ==="
    else
        echo "=== h354: FAIL — see the logs above ==="
    fi
    return $bad
}

FAILED=0
case "$ARM" in
    build)   run_build   || FAILED=1 ;;
    harvest) harvest     || FAILED=1 ;;
    all)     run_build || FAILED=1; harvest || FAILED=1 ;;
esac
exit "$FAILED"
