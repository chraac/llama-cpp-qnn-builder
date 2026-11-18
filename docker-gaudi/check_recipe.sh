#!/bin/bash
# check_recipe.sh -- the regime-recipe preflight (h478 item 3).
#
# WHAT THIS IS
#   The candidate recipe is `-nkvo 0` + GGML_GAUDI_CLAIM_EXTRA=1 (KV offload
#   ON, the delta-tower claims ON) against the shipped default `-nkvo 1` +
#   claims OFF. It buys decode and costs prefill; the flag alone loses
#   15.85 % decode (h443), so the recipe is the PAIR, never the flag. It is
#   therefore licensed only for a DECODE-DOMINANT run. This preflight refuses
#   it on anything else:
#
#     -p > -n    prefill-dominant  -> REFUSE (exit 1)
#     -n >= -p   decode-dominant   -> ACCEPT (exit 0)
#
#   `-p` and `-n` are llama-bench's shapes (prompt tokens, generated tokens).
#   A bare bench cell such as `-p 32 -n 16` is REFUSED on purpose: it is a
#   measurement cell, not a deployment profile. A deployment that reads long
#   prompts and generates more than it reads (e.g. -p 512 -n 4096) accepts.
#
#   The refusal is the point (plan h478 gate (d)): a preflight that cannot
#   tell a prefill-dominant run from a decode one is advisory at best, and the
#   `--selftest` proves both directions, including exit non-zero on refusal.
#
# EXIT  0 = accept, 1 = refuse, 2 = usage / unclassifiable input
#
# USAGE
#   docker-gaudi/check_recipe.sh -p <prompt_tokens> -n <gen_tokens>
#   docker-gaudi/check_recipe.sh --selftest
#   docker-gaudi/check_recipe.sh --help
#
# h483: the gate that belongs in check_gates.sh is `--selftest` (it fails when
# the rule stops refusing). The card-cold callers use the two-number form.
set -u

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
RECIPE='-nkvo 0 + GGML_GAUDI_CLAIM_EXTRA=1'
DEFAULT='-nkvo 1 + claims OFF'

usage() {
    echo "usage: check_recipe.sh -p <prompt_tokens> -n <gen_tokens> | --selftest [-h]"
    sed -n '/^# EXIT/,/^# h483:/p' "$0" | sed 's/^# \{0,1\}//' | sed '$d' | sed 's/^/  /'
    exit 2
}

verdict() { # <p> <n> -> prints the verdict; exit 0 accept / 1 refuse
    local p=$1 n=$2
    if [ "$p" -eq 0 ] && [ "$n" -eq 0 ]; then
        echo "check_recipe: -p 0 -n 0 -> REFUSE (no work; cannot license the recipe)"
        return 1
    fi
    if [ "$p" -gt "$n" ]; then
        echo "check_recipe: -p $p -n $n -> REFUSE (prefill-dominant: $p > $n; keep the default $DEFAULT)"
        return 1
    fi
    echo "check_recipe: -p $p -n $n -> ACCEPT (decode-dominant: $n >= $p; the recipe $RECIPE is licensed)"
    return 0
}

selftest() {
    local fails=0 out g
    _case() { # <expected exit> <label> <p> <n> <pattern> [extra args...]
        local e=$1 l=$2 p=$3 n=$4 pat=$5; shift 5
        out=$(bash "$SELF" "$@" 2>&1); g=$?
        if [ "$g" -ne "$e" ]; then
            printf '  FAIL %-42s exit %s (want %s)\n' "$l" "$g" "$e"
            printf '%s\n' "$out" | sed 's/^/       /'
            fails=$((fails + 1)); return 0
        fi
        if ! printf '%s\n' "$out" | grep -q -- "$pat"; then
            printf '  FAIL %-42s output lacks %s\n' "$l" "$pat"
            printf '%s\n' "$out" | sed 's/^/       /'
            fails=$((fails + 1)); return 0
        fi
        printf '  OK   %-42s exit %s\n' "$l" "$g"
    }

    echo "=== check_recipe --selftest (planted shapes) ==="
    _case 1 'prefill-only -p 512 -n 0 refuses'   512 0 'REFUSE'  -p 512 -n 0
    _case 1 'bench cell -p 32 -n 16 refuses'      32 16 'REFUSE' -p 32 -n 16
    _case 1 'no work -p 0 -n 0 refuses'            0  0 'REFUSE' -p 0 -n 0
    _case 0 'decode-only -p 0 -n 128 accepts'      0 128 'ACCEPT' -p 0 -n 128
    _case 0 'window -p 16 -n 128 accepts'         16 128 'ACCEPT' -p 16 -n 128
    _case 0 'boundary -p 32 -n 32 accepts'        32  32 'ACCEPT' -p 32 -n 32
    _case 0 'long decode -p 512 -n 4096 accepts' 512 4096 'ACCEPT' -p 512 -n 4096
    _case 2 'non-numeric -p abc is usage'          0  0 'usage'   -p abc -n 16
    _case 2 'missing -n is usage'                  0  0 'usage'   -p 32
    _case 2 'no arguments is usage'                0  0 'usage'

    if [ "$fails" -ne 0 ]; then
        echo "check_recipe --selftest: FAIL ($fails case(s)) -- the rule is not live"
        return 1
    fi
    echo "check_recipe --selftest: PASS (refuses prefill-dominant, accepts decode-dominant, usage exit 2)"
    return 0
}

[ "${1:-}" = "--selftest" ] && { selftest; exit $?; }
case "${1:-}" in -h|--help) usage;; esac

P=''; N=''; have_p=0; have_n=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        -p|--prefill) [ "$#" -ge 2 ] || usage; P=$2; have_p=1; shift 2;;
        -n|--decode)  [ "$#" -ge 2 ] || usage; N=$2; have_n=1; shift 2;;
        *) usage;;
    esac
done
[ "$have_p" -eq 1 ] && [ "$have_n" -eq 1 ] || usage
case "$P$N" in *[!0-9]*) usage;; esac

verdict "$P" "$N"
exit $?
