#!/bin/bash
# h490 -- the regime pair re-measure: EXTRA **and** DELTA, the documented
# candidate at the tip (card slot 2, the round's only 27B lane).
#
# PRE-REGISTERED DECISION RULE (plan h490, verbatim)
#   Ship only if (a) cross-regime greedy text equal, 2/2 per arm, non-empty, one
#   hash; (b) determinism 8/8 with THIS session's hash; (c) the pair reproduced
#   in one container (decode >= +2.5 %, prefill loss <= 5.5 %); (d) the
#   preflight refuses prefill-dominant runs. Any failure -> BURY in §6 with the
#   killing number, no knob, no recipe line.
#   Falsifier: a non-empty text difference between the two recipes -> BURY,
#   unconditionally. decode gain < +2.5 % or prefill loss > 5.5 % -> the pair
#   has moved at the tip; record and re-decide, do not ship the old numbers.
#
# WHY THIS DRIVER EXISTS
#   h478 buried the EXTRA-only recipe (tg16 8.91 -> 7.46 = -16.27 %) because a
#   transcription error left DELTA unset, so GGML_OP_GATED_DELTA_NET -- 63.3 % of
#   decode -- stayed on the CPU (ggml-gaudi.cpp:1756-1762). h448's measured pair
#   set EXTRA=1 AND DELTA=1: +4.98 % decode / -5.53 % prefill, text
#   9ff5e679ab4cae55 (dev b4baab5fc). That pair was NEVER re-measured at the
#   current tip. This driver measures it as written.
#
# THE RECIPE IS THE PAIR, NEVER THE FLAG
#   candidate : -nkvo 0 (KV offload ON) + GGML_GAUDI_CLAIM_EXTRA=1 + ..._DELTA=1
#   shipped   : -nkvo 1 (KV offload off) + both claims EMPTY (not "0" -- env_on
#               treats "0" as ON, so the off arm is an empty assignment)
#   The flag alone loses 15.85 % decode (h443); EXTRA alone loses 16.27 % (h478).
#
# ARMS (every arm prints its flags and a config line)
#   det   1B p1_race.sh x8: P1_NKVO=0, P1_CLAIM_EXTRA=1, P1_CLAIM_DELTA=1,
#         P1_TOK=64. Asserts the config line shows NKVO=0 AND BOTH claim rows,
#         all 8 generations non-empty, and 8/8 one hash. Prints the hash to
#         re-baseline THIS session.
#   text  27B llama-cli -c 512 -p France -n 128 -ngl 99 <kv> -s <seed> -st
#         --temp 0, side shipped|cand, two runs each. Hashes compared ONLY after
#         both sides' outputs are non-empty and each side is 2/2 one hash.
#         (cand = -kvo + claims ON; shipped = -nkvo + claims OFF.)
#   pair  27B llama-bench -p 32 -n 16 -ngl 99 -nkvo <0|1> -r <rep> -lm dio,
#         reversed orders: pass a = ship,cand; pass b = cand,ship. `pair` (bare)
#         = both passes in THIS container, 4 x 27B loads. If a load wedges the
#         14 GB host, run `pair a` and `pair b` as separate invocations and
#         record the comparison as two containers. `pair sum` re-reads the logs.
#   ship  card-free: emit the README recipe line and the h489 row list. Emit
#         ONLY on a pass.
#
# LOAD BUDGET  8 x 27B (2 text shipped + 2 text cand + 4 pair), 8 x 1B (det).
#
# USAGE
#   ./h490_probe.sh det
#   ./h490_probe.sh text shipped|cand
#   ./h490_probe.sh pair [a|b|sum|all]
#   ./h490_probe.sh ship
#
# STAGING (run_device.sh syncs build_gaudi/ but NOT docker-gaudi/h490_probe.sh):
#   cp docker-gaudi/h490_probe.sh build_gaudi/
#   ./docker-gaudi/run_device.sh --host U@H -- bash ./h490_probe.sh det
#
# ENV (all optional; every arm prints the values it used)
#   H490_CLAIM          pair|extra  candidate claim set   (default pair)
#   H490_M1B            the 1B model for det
#   H490_M27            the 27B model
#   H490_PAIR_REPEATS   llama-bench -r for the pair        (default 3)
#   H490_SEED           llama-cli -s for the text arm     (default 42)
#   H490_DECODE_MIN     decode gain bar, %                (default 2.5)
#   H490_PREFILL_MAX    prefill loss bar, %               (default 5.5)
#   H490_BAND_DECODE    h447 27b-tg16 band, %             (default 3.3)
#   H490_BAND_PREFILL   h447 27b-pp32 band, %             (default 2.3)
#
# A MOCK line or a missing [gaudi-device] attestation voids an arm.
set -u

M27=${H490_M27:-models/Qwen3.8-27B-q4.gguf}
M1B=${H490_M1B:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}
CLAIM=${H490_CLAIM:-pair}
case "$CLAIM" in
    pair)  CAND_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"; D=1;;
    extra) CAND_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA="; D="";;
    *) echo "h490: H490_CLAIM must be 'pair' or 'extra', got '$CLAIM'" >&2; exit 2;;
esac
SHIP_ENV="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="
REP=${H490_PAIR_REPEATS:-3}
SEED=${H490_SEED:-42}
DECODE_MIN=${H490_DECODE_MIN:-2.5}
PREFILL_MAX=${H490_PREFILL_MAX:-5.5}
BAND_DECODE=${H490_BAND_DECODE:-3.3}
BAND_PREFILL=${H490_BAND_PREFILL:-2.3}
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

config_line() { # $1 = arm, $2 = kv flag, $3 = claims env, $4 = model, $5 = shape
    echo "=== config: arm=$1 recipe=$CLAIM kv=$2 model=$4 shape=$5 ==="
    echo "=== config: claims='$3' rev=${REV:-n/a} host=$(hostname 2>/dev/null || echo unknown) ==="
}

# ---- det: the determinism gate on the candidate recipe ----------------------
arm_det() {
    local log="$OUT/h490_det.$REV.log" st fails=0 h
    echo "=== h490 det: 1B x8 determinism, candidate recipe (rev $REV) ==="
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
    if [ "$CLAIM" = pair ] && ! grep -q '^=== config: .*CLAIM_DELTA=1' "$log"; then
        echo "  !! the p1_race config line does not show CLAIM_DELTA=1 (the driver dropped the pair)" >&2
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
    if [ "$st" -ne 0 ]; then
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
        *) echo "h490 text: side must be shipped|cand" >&2; return 2;;
    esac
    rm -f "$OUT/h490_text_${side}.$REV.hash"     # never compare a stale hash
    echo "=== h490 text/$side: 27B greedy, -n 128, temp 0, seed $SEED (rev $REV) ==="
    echo "  flags: ./llama-cli -m $M27 -c 512 -p France -n 128 -ngl 99 $kv -s $SEED -st --temp 0"
    config_line "text/$side" "$kv" "$envs" "$M27" "27B n128 temp0 seed$SEED"
    for i in 1 2; do
        log="$OUT/h490_text_${side}_$i.$REV.log"
        txt="$OUT/h490_text_${side}_$i.$REV.txt"
        rm -f "$txt"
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
    echo "$h1" > "$OUT/h490_text_${side}.$REV.hash"
    echo "text/$side: OK ($h1, 2/2 non-empty, one hash)"
    text_cmp
}

text_cmp() {
    local hs="$OUT/h490_text_shipped.$REV.hash" hc="$OUT/h490_text_cand.$REV.hash"
    local a b
    if [ ! -s "$hs" ] || [ ! -s "$hc" ]; then
        echo "  cross-regime: pending (run the other side; compare only after both are non-empty)"
        return 0
    fi
    # never compare hashes without asserting the underlying outputs are non-empty
    if [ ! -s "$OUT/h490_text_shipped_1.$REV.txt" ] || [ ! -s "$OUT/h490_text_shipped_2.$REV.txt" ] \
       || [ ! -s "$OUT/h490_text_cand_1.$REV.txt" ] || [ ! -s "$OUT/h490_text_cand_2.$REV.txt" ]; then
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
    log="$OUT/h490_pair_${tag}.$REV.log"
    echo "--- pair $tag: -nkvo $kv claims $side -> $log"
    echo "  flags: ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo $kv -r $REP -lm dio"
    config_line "pair/$tag" "-nkvo $kv" "$e" "$M27" "27B pp32+tg16 r$REP"
    env $e ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo "$kv" -r "$REP" -lm dio \
        > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    if ! grep -q '^| qwen' "$log"; then
        echo "  !! no table row (exit $rc) -- abort/unsupported?"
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
    local log="$OUT/h490_pair_$1_$2.$REV.log"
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
        printf "  %-6s ship %8.2f -> cand %8.2f   %+6.2f %%  (±%.2f pp)  band %s %% %s | gate %s\n", \
               l, m1, m0, p, ci, band, (clears ? "CLEARED" : "BELOW (not a cell)"), \
               (gate ? "PASS" : "FAIL")
        exit !gate
    }'
    return $?
}

arm_pair_sum() {
    local rc=0 cell ps pss qs qss pc pcs qc qcs m_s m_ss m_c m_cs kind
    echo "=== h490 pair summary: medians over the two reversed passes (rev $REV) ==="
    echo "  bars: decode >= +${DECODE_MIN} %, prefill loss <= ${PREFILL_MAX} % (plan h490)"
    echo "  bands (h447, b4baab5fc): 27b-tg16 ${BAND_DECODE} %, 27b-pp32 ${BAND_PREFILL} %"
    for cell in pp32 tg16; do
        read -r ps pss <<<"$(pcell a ship "$cell")"
        read -r qs qss <<<"$(pcell b ship "$cell")"
        read -r pc pcs <<<"$(pcell a cand "$cell")"
        read -r qc qcs <<<"$(pcell b cand "$cell")"
        printf "  %-4s ship: a=%s±%s b=%s±%s | cand: a=%s±%s b=%s±%s\n" "$cell" \
            "${ps:--}" "${pss:--}" "${qs:--}" "${qss:--}" \
            "${pc:--}" "${pcs:--}" "${qc:--}" "${qcs:--}"
        read -r m_s m_ss <<<"$(med "$ps" "${pss:-0}" "$qs" "${qss:-0}")"
        read -r m_c m_cs <<<"$(med "$pc" "${pcs:-0}" "$qc" "${qcs:-0}")"
        case "$cell" in pp32) kind=prefill;; tg16) kind=decode;; esac
        pair_delta "$cell" "$m_s" "${m_ss:-0}" "$m_c" "${m_cs:-0}" "$kind" || rc=1
    done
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
            echo "=== h490 pair: 4 x 27B loads in ONE container (the plan's form) ==="
            echo "  if a load wedges the host, re-run as 'pair a' and 'pair b' (2 loads"
            echo "  each) and record the comparison as two containers, not one."
            local rc=0
            pair_order_a || rc=1
            pair_order_b || rc=1
            arm_pair_sum || rc=1
            return $rc;;
        *) echo "h490 pair: expected a|b|sum|all" >&2; return 2;;
    esac
}

# ---- ship: the two artefacts h489 needs ------------------------------------
arm_ship() {
    cat <<'TXT'
=== h490 ship: the gated opt-in (card-free) ===

README recipe line (emit ONLY if gates (a)-(d) pass; otherwise BURY in §6):

  **Decode-heavy service: `-nkvo 0` + `GGML_GAUDI_CLAIM_EXTRA=1` +
  `GGML_GAUDI_CLAIM_DELTA=1`** (KV offload on, delta-tower claims on -- the pair
  is REQUIRED: the flag alone loses 15.85 % decode (h443) and EXTRA alone loses
  16.27 % (h478), because DELTA off leaves GATED_DELTA_NET, 63.3 % of decode, on
  the CPU). **Prefill-heavy: the default** (`-nkvo 1`, claims off).
  `docker-gaudi/check_recipe.sh -p <prompt_tokens> -n <gen_tokens>` refuses it
  when `-p` > `-n`.

Env-row list for h489 (docker-compose-run.yml + check_gates.sh):

  1. docker-compose-run.yml: NO new rows. GGML_GAUDI_CLAIM_EXTRA and
     GGML_GAUDI_CLAIM_DELTA are already forwarded on BOTH services
     (gaudi-run + gaudi-device). `-nkvo` is a CLI flag, never an env row.
     Verify: grep -c GGML_GAUDI_CLAIM_EXTRA docker-gaudi/docker-compose-run.yml
     (expect 2; same for CLAIM_DELTA).
  2. check_gates.sh: the `check_recipe.sh --selftest` gate is already present
     (h483, line ~333). No new gate; verify it still exits 0.
  3. Do NOT put GGML_GAUDI_CLAIM_EXTRA=1 or ..._DELTA=1 in the compose
     defaults: the recipe stays opt-in; the shipped default is `-nkvo 1` +
     claims OFF.
  4. README: the recipe line above, as an advisory row.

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

cd /mnt/build_gaudi || { echo "h490: /mnt/build_gaudi is not mounted" >&2; exit 1; }
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"

case "${1:-}" in
    det)  arm_det;;
    text) shift; arm_text "${1:-}";;
    pair) shift; arm_pair "${1:-all}";;
    ""|-h|--help) usage; exit 2;;
    *) echo "h490: unknown arm '$1'" >&2; usage; exit 2;;
esac
