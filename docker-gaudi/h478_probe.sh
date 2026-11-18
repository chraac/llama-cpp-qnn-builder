#!/bin/bash
# h478 -- the regime recipe: ship it gated, or bury it with the number
# (card slot 3; authored phase A card-free, run by the h478 card lane).
#
# PRE-REGISTERED DECISION RULE (plan h478, verbatim)
#   Ship only if (a) cross-regime greedy text equal, 2/2 per arm, non-empty, one
#   hash; (b) determinism 8/8 with THIS session's hash; (c) the pair reproduced
#   in one container (decode >= +2.5 %, prefill loss <= 5.5 %); (d) the
#   preflight refuses prefill-dominant runs. Any failure -> BURY in §6 with the
#   killing number, no knob, no recipe line.
#   Falsifier: the two recipes produce different non-empty text for the same
#   prompt and seed -> bury, unconditionally.
#
# WHY THIS DRIVER EXISTS
#   h448 measured the live pair `-nkvo 0` + claims ON against the shipped
#   `-nkvo 1` + claims OFF: +4.98 % decode / -5.53 % prefill, greedy text 2/2
#   (9ff5e679ab4cae55 at -n 32). Two gates were never taken: cross-regime text
#   equality and determinism ON the candidate. Without them "documented" is a
#   perf-only claim. The driver gap is closed: p1_race.sh carries P1_NKVO and
#   forwards P1_CLAIM_EXTRA/P1_CLAIM_DELTA and prints them (committed 6d800384,
#   h463). Verify it; do not redo it.
#
# CONFIG CONTRADICTION, STATED (read before changing H478_CLAIM)
#   The plan's recipe line (item 3, and the outcome sentence) spells the
#   candidate as `-nkvo 0` + GGML_GAUDI_CLAIM_EXTRA=1. h448's measured pair set
#   EXTRA=1 AND DELTA=1. The default here is the recipe that would SHIP
#   (H478_CLAIM=extra), because the gates must test what ships; H478_CLAIM=pair
#   reproduces h448's exact arm. If the EXTRA-only pair misses the h448
#   numbers, the DELTA axis is the first suspect -- that is a §6 finding, not
#   a re-tune.
#
# IDENTITY (verify before running)
#   dev    h:/code/cpp/ml/llama.cpp @ a9512a604 (no regime default moved)
#   build  build_gaudi/ @ build_rev.txt (must match the dev tip)
#   card   chraac@192.168.1.115, HL-225, slot 3
#
# ARMS (every arm prints its flags and the resolved config line)
#   det    1B  p1_race.sh x8: P1_NKVO=0, P1_CLAIM_EXTRA=1 (+DELTA in pair
#          mode), P1_TOK=64. Asserts the config line shows the recipe, all 8
#          generations non-empty, and 8/8 one hash. Prints THIS session's hash.
#   text   27B llama-cli -m 27B -c 512 -p France -n 128 -ngl 99 <kv> -s <seed>
#          -st --temp 0, side shipped|cand, two runs each (2 x 27B loads per
#          side). Hashes are compared only after both sides' outputs are
#          non-empty and each side is 2/2 one hash.
#   pair   27B llama-bench -m 27B -p 32 -n 16 -ngl 99 -nkvo <0|1> -r <rep>
#          -lm dio, reversed orders: pass a = ship,cand; pass b = cand,ship.
#          `pair` (bare) = both passes in THIS container, 4 x 27B loads (the
#          plan's budget). A third 27B process can wedge the 14 GB host: if it
#          does, run `pair a` and `pair b` as separate invocations (2 loads
#          each) and record the comparison as two containers, not one.
#          `pair sum` re-reads the logs. Medians = midpoint of the two passes,
#          +- = max(within-pass sd, half the pass gap).
#   ship   no device: emit the README recipe line and the env-row list for h483.
#
# LOAD BUDGET  8 x 27B (2 text shipped + 2 text cand + 4 pair), 8 x 1B (det).
#
# USAGE
#   ./h478_probe.sh det
#   ./h478_probe.sh text shipped|cand
#   ./h478_probe.sh pair [a|b|sum|all]
#   ./h478_probe.sh ship
#
# STAGING (run_device.sh ships only compose/run_in_container.sh/p1_race.sh;
# a probe driver must be copied into build_gaudi/ first):
#   cp docker-gaudi/h478_probe.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host U@H -- bash ./h478_probe.sh det
#
# ENV (all optional; every arm prints the values it used)
#   H478_CLAIM          extra|pair   candidate claim set   (default extra)
#   H478_M1B            the 1B model for det
#   H478_PAIR_REPEATS   llama-bench -r for the pair        (default 3)
#   H478_SEED           llama-cli -s for the text arm     (default 42)
#   H478_DECODE_MIN     decode gain bar, %                (default 2.5)
#   H478_PREFILL_MAX    prefill loss bar, %               (default 5.5)
#   H478_BAND_DECODE    h447 27b-tg16 band, %             (default 3.3)
#   H478_BAND_PREFILL   h447 27b-pp32 band, %             (default 2.3)
#
# A MOCK line or a missing [gaudi-device] attestation voids an arm.
set -u

M27=models/Qwen3.8-27B-q4.gguf
M1B=${H478_M1B:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}
CLAIM=${H478_CLAIM:-extra}
case "$CLAIM" in
    extra) CAND_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA="; D="";;
    pair)  CAND_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"; D=1;;
    *) echo "h478: H478_CLAIM must be 'extra' or 'pair', got '$CLAIM'" >&2; exit 2;;
esac
SHIP_ENV="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="
REP=${H478_PAIR_REPEATS:-3}
SEED=${H478_SEED:-42}
DECODE_MIN=${H478_DECODE_MIN:-2.5}
PREFILL_MAX=${H478_PREFILL_MAX:-5.5}
BAND_DECODE=${H478_BAND_DECODE:-3.3}
BAND_PREFILL=${H478_BAND_PREFILL:-2.3}
EMPTY_HASH=e3b0c44298fc1c14       # sha256("")[0:16]; never a valid text hash

usage() {
    sed -n '/^# USAGE$/,/^# STAGING/p' "$0" | sed 's/^# \{0,1\}//' | sed '$d'
}

attest() { # $1 = log -> 0 when a real Gaudi2 ran it
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line) -- run void" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2
        return 1
    fi
    return 0
}

config_line() { # $1 = arm, $2 = kv flag, $3 = claims env, $4 = model, rest = shape
    local arm=$1 kv=$2 claims=$3 model=$4 shape="$5"
    echo "=== config: arm=$arm recipe=$CLAIM kv=$kv model=$model shape=$shape ==="
    echo "=== config: claims='$claims' rev=${REV:-n/a} host=$(hostname 2>/dev/null || echo unknown) ==="
}

# ---- det: the determinism gate on the candidate recipe ----------------------
arm_det() {
    local log="$OUT/h478_det.$REV.log" st fails=0 h
    echo "=== h478 det: 1B x8 determinism, candidate recipe (rev $REV) ==="
    echo "  flags: ./p1_race.sh -c 512"
    echo "  env:   P1_MODEL=$M1B P1_RUNS=8 P1_TOK=64 P1_NKVO=0 P1_CLAIM_EXTRA=1 P1_CLAIM_DELTA=${D:-<empty>}"
    config_line det -kvo "$CAND_ENV" "$M1B" "1B p1_race x8 tok64"
    env P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=0 \
        P1_CLAIM_EXTRA=1 P1_CLAIM_DELTA="$D" \
        ./p1_race.sh -c 512 2>&1 | tee "$log"
    st=${PIPESTATUS[0]}

    if ! grep -q '^=== config: .*NKVO=0' "$log"; then
        echo "  !! the p1_race config line does not show NKVO=0 (the driver dropped the flag)" >&2
        fails=1
    fi
    if ! grep -q '^=== config: .*CLAIM_EXTRA=1' "$log"; then
        echo "  !! the p1_race config line does not show CLAIM_EXTRA=1 (the driver dropped the claims)" >&2
        fails=1
    fi
    if [ "$(grep -cE '^run [0-9]+: [0-9a-f]{16}$' "$log")" -ne 8 ]; then
        echo "  !! fewer than 8 hashed runs -- the gate did not run 8 times" >&2
        fails=1
    fi
    if grep -q 'EMPTY GENERATION' "$log"; then
        echo "  !! an empty generation -- not a hash, a load/launch failure" >&2
        fails=1
    fi
    h=$(sed -nE 's/^determinism: OK \(8\/8 = ([0-9a-f]{16})\)$/\1/p' "$log" | tail -1)
    if [ -z "$h" ]; then
        echo "  !! no 'determinism: OK (8/8 = <hash>)' line" >&2
        fails=1
    fi
    if [ $st -ne 0 ]; then
        echo "  !! p1_race.sh exited $st" >&2
        fails=1
    fi
    echo "  this session's hash: ${h:-ABSENT}  (record it; determinism re-baselines per session)"
    if [ "$fails" -ne 0 ]; then
        echo "det: FAIL (gate (b) does not hold)" >&2
        return 1
    fi
    echo "det: OK (8/8 = $h, non-empty, the config line shows the recipe)"
    return 0
}

# ---- text: cross-regime greedy equality ------------------------------------
arm_text() { # shipped|cand
    local side=${1:-} envs kv log txt h h1='' h2='' i rc=0
    case "$side" in
        shipped) envs=$SHIP_ENV; kv=-nkvo;;
        cand)    envs=$CAND_ENV; kv=-kvo;;
        *) echo "h478 text: side must be shipped|cand" >&2; return 2;;
    esac
    echo "=== h478 text/$side: 27B greedy, -n 128, temp 0, seed $SEED (rev $REV) ==="
    echo "  flags: ./llama-cli -m $M27 -c 512 -p France -n 128 -ngl 99 $kv -s $SEED -st --temp 0"
    config_line "text/$side" "$kv" "$envs" "$M27" "27B n128 temp0 seed$SEED"
    for i in 1 2; do
        log="$OUT/h478_text_${side}_$i.$REV.log"
        txt="$OUT/h478_text_${side}_$i.$REV.txt"
        env $envs ./llama-cli -m "$M27" -c 512 -p France -n 128 -ngl 99 \
            "$kv" -s "$SEED" -st --temp 0 > "$log" 2>&1
        if [ $? -ne 0 ] || ! attest "$log"; then
            echo "  !! run $i failed or is not on the Gaudi2 (see $log)" >&2
            rc=1; continue
        fi
        sed -n '/^> France$/,/^Exiting/p' "$log" \
            | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$txt"
        if [ ! -s "$txt" ]; then
            echo "  !! run $i: EMPTY GENERATION -- refusing to hash it" >&2
            rc=1; continue
        fi
        h=$(sha256sum "$txt" | cut -c1-16)
        if [ "$h" = "$EMPTY_HASH" ]; then
            echo "  !! run $i: sha256(\"\") -- refusing to hash it" >&2
            rc=1; continue
        fi
        echo "  run $i: $h ($(wc -c < "$txt") B)"
        case "$i" in 1) h1=$h;; 2) h2=$h;; esac
    done
    if [ "$rc" -ne 0 ] || [ -z "$h1" ] || [ -z "$h2" ]; then
        echo "text/$side: FAIL (no usable text)" >&2
        return 1
    fi
    if [ "$h1" != "$h2" ]; then
        echo "text/$side: FAIL (2 distinct hashes: $h1 vs $h2)" >&2
        return 1
    fi
    echo "$h1" > "$OUT/h478_text_${side}.$REV.hash"
    echo "text/$side: OK ($h1, 2/2 non-empty, one hash)"
    text_cmp
}

text_cmp() {
    local hs="$OUT/h478_text_shipped.$REV.hash" hc="$OUT/h478_text_cand.$REV.hash"
    local a b
    if [ ! -s "$hs" ] || [ ! -s "$hc" ]; then
        echo "  cross-regime: pending (run the other side; compare only after both are non-empty)"
        return 0
    fi
    # never compare hashes without asserting the underlying outputs are non-empty
    if [ ! -s "$OUT/h478_text_shipped_1.$REV.txt" ] || [ ! -s "$OUT/h478_text_shipped_2.$REV.txt" ] \
       || [ ! -s "$OUT/h478_text_cand_1.$REV.txt" ] || [ ! -s "$OUT/h478_text_cand_2.$REV.txt" ]; then
        echo "  cross-regime: NOT COMPARABLE (a text file is empty) -- gate (a) FAIL" >&2
        return 1
    fi
    a=$(cat "$hs"); b=$(cat "$hc")
    if [ "$a" = "$b" ]; then
        echo "  cross-regime text: EQUAL ($a) -- gate (a) PASS"
        return 0
    fi
    echo "  cross-regime text: DIFFERENT ($a vs $b) -- gate (a) FAIL -> BURY" >&2
    echo "  (a difference explained by a numeric-order path is still a difference)" >&2
    return 1
}

# ---- pair: the two-cell A/B, reversed orders -------------------------------
# One llama-bench load yields BOTH the pp32 and the tg16 row (-p 32 -n 16).
pair_load() { # <tag> <nkvo 0|1> <shipped|cand>
    local tag=$1 kv=$2 side=$3 e log rc
    if [ "$side" = cand ]; then e=$CAND_ENV; else e=$SHIP_ENV; fi
    log="$OUT/h478_pair_${tag}.$REV.log"
    echo "--- pair $tag: -nkvo $kv claims $side -> $log"
    echo "  flags: ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo $kv -r $REP -lm dio"
    config_line "pair/$tag" "-nkvo $kv" "$e" "$M27" "27B pp32+tg16 r$REP"
    env $e ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo "$kv" -r "$REP" -lm dio \
        > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    if ! grep -q '^| qwen' "$log"; then
        echo "  !! no table row (exit $rc) -- abort/unsupported?" >&2
        grep -nE 'abort|Aborted|GGML_ASSERT|cannot run|not supported|alloc/map failed|error' "$log" \
            | tail -4 | sed 's/^/  ! /' >&2
        return 1
    fi
    grep -E '^\| qwen' "$log" | sed 's/^/  /'
    return 0
}

pair_order_a() { local rc=0; pair_load a_ship 1 shipped || rc=1; pair_load a_cand 0 cand || rc=1; return $rc; }
pair_order_b() { local rc=0; pair_load b_cand 0 cand || rc=1; pair_load b_ship 1 shipped || rc=1; return $rc; }

cellval() { # $1 log, $2 test (pp32|tg16) -> "mean sd"; empty when no row
    awk -F'|' -v want="$2" '
        /^\|/ && /±/ {
            n = 0; delete f
            for (i = 1; i <= NF; i++) {
                gsub(/^[ \t]+|[ \t]+$/, "", $i)
                if ($i != "") f[++n] = $i
            }
            if (f[n-1] == want) {
                v = f[n]; gsub(/±/, " ", v)
                if (split(v, a, /[ \t]+/) >= 2) { print a[1], a[2]; exit }
            }
        }' "$1"
}

pcell() { # <pass a|b> <side ship|cand> <test> -> "mean sd"
    local log="$OUT/h478_pair_$1_$2.$REV.log"
    [ -f "$log" ] && cellval "$log" "$3"
}

# two pass samples -> median (= midpoint) and +- = max(within sd, half gap)
med() { # $1 m_a $2 sd_a $3 m_b $4 sd_b
    awk -v a="$1" -v sa="$2" -v b="$3" -v sb="$4" 'BEGIN{
        if (a == "" || b == "") exit
        m = (a + b) / 2
        g = (a > b) ? (a - b) / 2 : (b - a) / 2
        s = (sa > sb) ? sa : sb
        if (g > s) s = g
        printf "%.2f %.2f", m, s
    }'
}

pair_delta() { # <label> <m_ship> <sd_ship> <m_cand> <sd_cand> <kind decode|prefill>
    local l=$1 m1=$2 s1=$3 m0=$4 s0=$5 kind=$6
    awk -v l="$l" -v m1="$m1" -v s1="$s1" -v m0="$m0" -v s0="$s0" \
        -v kind="$kind" -v dmin="$DECODE_MIN" -v pmax="$PREFILL_MAX" \
        -v bd="$BAND_DECODE" -v bp="$BAND_PREFILL" 'BEGIN{
        if (m1 == "" || m0 == "") { printf "  %-10s no row on one side\n", l; exit 1 }
        p = (m0 - m1) / m1 * 100
        ci = (s1 + s0) / m1 * 100
        band = (kind == "decode") ? bd : bp
        absp = (p < 0) ? -p : p
        clears = (absp + 1e-9 >= band)
        if (kind == "decode") gate = (p + 1e-9 >= dmin)
        else                  gate = (-p + 1e-9 <= pmax)     # loss = -p
        printf "  %-10s ship %8.2f -> cand %8.2f   %+6.2f %%  (±%.2f pp)  band %s %% %s | gate %s\n", \
               l, m1, m0, p, ci, band, (clears ? "CLEARED" : "BELOW (not a cell)"), \
               (gate ? "PASS" : "FAIL")
        exit !gate
    }'
    return $?
}

arm_pair_sum() {
    local rc=0
    local ps qs pc qc psm pss pcm pcs qsm qss qcm qcs
    echo "=== h478 pair summary: medians over the two reversed passes (rev $REV) ==="
    echo "  bars: decode >= +${DECODE_MIN} %, prefill loss <= ${PREFILL_MAX} % (plan h478)"
    echo "  bands (h447, b4baab5fc): 27b-tg16 ${BAND_DECODE} %, 27b-pp32 ${BAND_PREFILL} %"
    for cell in pp32 tg16; do
        read -r ps pss <<<"$(pcell a ship "$cell")"
        read -r qs qss <<<"$(pcell b ship "$cell")"
        read -r pc pcs <<<"$(pcell a cand "$cell")"
        read -r qc qcs <<<"$(pcell b cand "$cell")"
        printf "  %-4s ship: a=%s±%s b=%s±%s | cand: a=%s±%s b=%s±%s\n" "$cell" \
            "${ps:--}" "${pss:--}" "${qs:--}" "${qss:--}" \
            "${pc:--}" "${pcs:--}" "${qc:--}" "${qcs:--}"
        case "$cell" in
            pp32) read -r psm pss <<<"$(med "$ps" "${pss:-0}" "$qs" "${qss:-0}")"
                  read -r pcm pcs <<<"$(med "$pc" "${pcs:-0}" "$qc" "${qcs:-0}")";;
            tg16) read -r qsm qss <<<"$(med "$ps" "${pss:-0}" "$qs" "${qss:-0}")"
                  read -r qcm qcs <<<"$(med "$pc" "${pcs:-0}" "$qc" "${qcs:-0}")";;
        esac
    done
    echo "  medians: ship pp32 ${psm:--}±${pss:--} tg16 ${qsm:--}±${qss:--} | cand pp32 ${pcm:--}±${pcs:--} tg16 ${qcm:--}±${qcs:--}"
    pair_delta tg16 "$qsm" "${qss:-0}" "$qcm" "${qcs:-0}" decode || rc=1
    pair_delta pp32 "$psm" "${pss:-0}" "$pcm" "${pcs:-0}" prefill || rc=1
    if [ "$rc" -ne 0 ]; then
        echo "pair: FAIL (gate (c) does not hold -- record the number, do not re-tune)" >&2
    else
        echo "pair: PASS (gate (c) holds)"
    fi
    return $rc
}

arm_pair() {
    case "${1:-all}" in
        a) pair_order_a;;
        b) pair_order_b;;
        sum) arm_pair_sum;;
        all|"")
            echo "=== h478 pair: 4 x 27B loads in ONE container (the plan's form) ==="
            echo "  if a load wedges the host, re-run as 'pair a' and 'pair b' (2 loads"
            echo "  each) and record the comparison as two containers, not one."
            local rc=0
            pair_order_a || rc=1
            pair_order_b || rc=1
            arm_pair_sum || rc=1
            return $rc;;
        *) echo "h478 pair: expected a|b|sum|all" >&2; return 2;;
    esac
}

# ---- ship: the two artefacts h483 needs ------------------------------------
arm_ship() {
    cat <<'TXT'
=== h478 ship: the gated opt-in (card-free) ===

README recipe line (emit ONLY if gates (a)-(d) pass; otherwise BURY in §6):

  **Decode-heavy service: `-nkvo 0` + `GGML_GAUDI_CLAIM_EXTRA=1`** (KV offload
  on, delta-tower claims on). **Prefill-heavy: the default** (`-nkvo 1`, claims
  off). The flag alone loses 15.85 % decode (h443) -- the recipe is the pair.
  `docker-gaudi/check_recipe.sh -p <prompt_tokens> -n <gen_tokens>` refuses it
  when `-p` > `-n`.

Env-row list for h483 (docker-compose-run.yml + check_gates.sh):

  1. docker-compose-run.yml: NO new rows. GGML_GAUDI_CLAIM_EXTRA and
     GGML_GAUDI_CLAIM_DELTA are already forwarded on BOTH services
     (gaudi-run and gaudi-device). `-nkvo` is a CLI flag, never an env row.
     Verify: grep -c GGML_GAUDI_CLAIM_EXTRA docker-gaudi/docker-compose-run.yml
     (expect 2).
  2. check_gates.sh: add one gate -- `bash docker-gaudi/check_recipe.sh
     --selftest` must exit 0 (a preflight that cannot refuse a prefill-
     dominant run is vacuous).
  3. Do NOT put GGML_GAUDI_CLAIM_EXTRA=1 in the compose defaults: the recipe
     stays opt-in and the shipped default is `-nkvo 1` + claims OFF.
  4. README: the recipe line above, as an advisory row (it is a service
     recommendation, not a new default).

Decision record (fill after the card arms):
  (a) text equal 2/2 per arm, non-empty, one hash : ______
  (b) determinism 8/8, this session's hash        : ______
  (c) pair: decode % / prefill loss %, one container : ______
  (d) check_recipe.sh --selftest                  : ______
  verdict: SHIP / BURY (with the killing number)
TXT
    return 0
}

# ---- dispatch --------------------------------------------------------------
# ship and usage are card-free; the measurement arms need /mnt/build_gaudi.
case "${1:-}" in
    ship) arm_ship; exit $?;;
    -h|--help) usage; exit 0;;
esac

cd /mnt/build_gaudi || { echo "h478: /mnt/build_gaudi is not mounted" >&2; exit 1; }
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

case "${1:-}" in
    det)  arm_det;;
    text) shift; arm_text "${1:-}";;
    pair) shift; arm_pair "${1:-all}";;
    ""|-h|--help) usage; exit 2;;
    *) echo "h478: unknown arm '$1'" >&2; usage; exit 2;;
esac
