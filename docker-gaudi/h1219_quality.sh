#!/bin/bash
# h1219 -- d16384 near-tie QUALITY battery: device-KV (-kvo) vs host-KV (-nkvo).
#
# h1211 found the device and host arms diverge at d16384 at ONE near-tie thinking
# token ("huge" vs "very long"). This battery feeds ~5 DIVERSE ~16K-token prompts
# (different topics, each with a groundable fact + a direct question) to llama-cli
# (NOT bench) at greedy temp 0, n_predict 96, in BOTH arms, and records where the
# response bodies first diverge plus both tails. The verdict (benign near-tie vs
# systematic defect) is judged from the fetched response files on the dev box.
#
# llama-cli's kv flag is BOOLEAN: -kvo = device KV, -nkvo = host KV (the device
# arm is the default no_kv_offload=false, -kvo is explicit). llama-bench would be
# NUMERIC -nkvo <0|1>; this is llama-cli, so it is NOT numeric.
#
# Text recipe is h1204/h1211's: chat mode `-st`, the prompt DISPLAYED, the region
# anchored on the `> <prompt>` echo (the load spinner writes to stdout but lands
# BEFORE the anchor, so raw-stdout hashing is wrong -- anchor the echo). The
# prompt is identical across the two kv arms, so the response-only sha differs iff
# the response differs.
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   bash h1219_quality.sh 1 2        # run prompts 1 and 2, both arms each
# Prompt 1 additionally gets a second device-arm repeat (same-arm determinism
# control at THIS rev/session, since temp-0 greedy was once a false oracle).
# Exit: 0 unless a fault / missing attestation / empty response / empty file.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1219: not inside the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
M27=models/Qwen3.8-27B-q4.gguf
TARGET_CHARS=$(( 16384 * 4 ))          # ~16K tokens at ~4 chars/token

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1219"; mkdir -p "$OUT" 2>/dev/null || OUT=/tmp/h1219; mkdir -p "$OUT"
LOG="$OUT/h1219_quality.$REV.log"; : > "$LOG" 2>/dev/null || true
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|Segmentation fault|segmentation fault|terminated|ggml_abort|assert|PAGE_FAULT|out of memory|Cannot allocate'
FAIL=0

say(){ echo "$@" | tee -a "$LOG"; }
strip(){ sed -E 's/\x1b\[[0-9;]*m//g'; }
load1(){ awk '{print $1}' /proc/loadavg; }
stamp(){ date '+%H:%M:%S'; }

attest(){ # attest <file> -> 0 hlthunk card, 1 mock, 2 missing
    [ -f "$1" ] || return 2
    grep -aq 'MOCK launcher' "$1" && return 1
    grep -aq 'hlthunk launcher: card' "$1"
}

# ---- five distinct topics: a coherent body (the groundable fact) + a question.
body(){ case "$1" in
 1) echo "In the middle of the fifteenth century a goldsmith named Johannes Gutenberg worked in the city of Mainz on a new method of reproducing books. Around the year 1440 he completed a movable-type printing press that used individually cast metal letters, oil-based ink, and a screw press adapted from winemaking. The device could produce hundreds of identical pages in a day, and its most famous early product was a Latin Bible printed in Mainz. Historians agree the year 1440 marks the completion of his press in Mainz, a milestone that helped carry literacy across Europe within a single generation.";;
 2) echo "Honeybees communicate the location of food through a movement called the waggle dance. In the 1940s the Austrian ethologist Karl von Frisch decoded the dance, showing that a returning forager conveys the direction of a food source by the angle of the dance relative to the vertical, and its distance by the duration of the straight waggle run. Other bees follow the dancer inside the dark hive, read the vibrations through their antennae, and then fly out to the indicated patch of flowers. The waggle dance remains one of the clearest examples of symbolic communication among insects.";;
 3) echo "The Grand Canyon was carved by the Colorado River over roughly six million years as the river cut down through the rising Colorado Plateau. The canyon walls expose nearly two billion years of layered sedimentary rock, from dark Vishnu schist at the bottom to pale Kaibab limestone near the rim. Each horizontal band records a different ancient environment, from shallow seas to desert dunes, and the deepest layers are far older than the canyon itself. Geologists still debate the exact timing, but the six million year figure for the main carving is the most widely cited estimate.";;
 4) echo "The first working transistor was demonstrated at Bell Labs in December 1947 by John Bardeen and Walter Brattain, who used two gold contacts pressed onto a germanium crystal to amplify an electrical signal. William Shockley, their colleague, soon developed the more robust junction transistor, which replaced the fragile point-contact design and made the device practical to manufacture. The transistor replaced bulky vacuum tubes and became the foundation of modern electronics, earning the three men the Nobel Prize in Physics in 1956.";;
 5) echo "Many deep sea creatures live in permanent darkness below two thousand meters, where sunlight cannot reach and the water is cold and under great pressure. The anglerfish is among the most striking: it lures prey with a glowing bulb on a stalk that it dangles in front of its mouth. The light is produced by a chemical reaction in which a molecule called luciferin is oxidized by the enzyme luciferase, a process known as bioluminescence. This same basic chemistry of luciferin and luciferase also underlies the glow of fireflies and many marine plankton.";;
 *) echo "";;
esac; }

question(){ case "$1" in
 1) echo "QUESTION: According to the passage above, in what year did Gutenberg complete his printing press, and in what city did he work? Answer in one or two sentences.";;
 2) echo "QUESTION: Based on the passage above, who decoded the honeybee waggle dance, and in which decade did he do it? Answer in one or two sentences.";;
 3) echo "QUESTION: According to the passage above, which river carved the Grand Canyon, and over roughly how many years? Answer in one or two sentences.";;
 4) echo "QUESTION: Based on the passage above, where and in what year was the first working transistor demonstrated? Answer in one or two sentences.";;
 5) echo "QUESTION: According to the passage above, what molecule does the anglerfish oxidize to make light, and below what depth does it live? Answer in one or two sentences.";;
 *) echo "";;
esac; }

anchor_of(){ case "$1" in
 1) echo "In the middle of the fifteenth";;
 2) echo "Honeybees communicate the location";;
 3) echo "The Grand Canyon was carved by the";;
 4) echo "The first working transistor was";;
 5) echo "Many deep sea creatures live in";;
 *) echo "";;
esac; }

mkprompt(){ # mkprompt <n> -> one-line ~16K-token prompt (body repeated + question)
    local n="$1" b s
    b="$(body "$n")"
    s="$b"
    while [ "${#s}" -lt "$TARGET_CHARS" ]; do s="$s $b"; done
    printf '%s  %s' "$s" "$(question "$n")"
}

gen_arm(){ # gen_arm <n> <dev|host> [rep]
    local n="$1" arm="$2" rep="${3:-}"
    local flag tag
    if [ "$arm" = dev ]; then flag="-kvo"; else flag="-nkvo"; fi
    if [ -n "$rep" ]; then tag="p${n}_${arm}_${rep}"; else tag="p${n}_${arm}"; fi
    local O="$OUT/${tag}.out" E="$OUT/${tag}.err"
    local prompt; prompt="$(mkprompt "$n")"
    local pchars=${#prompt}
    if [ -z "$prompt" ]; then say "  !! prompt $n EMPTY -- internal error"; FAIL=1; return 1; fi
    say "===== PROMPT $n arm=$arm flag=$flag -c 20480 -n 96 --temp 0 --ignore-eos -st load=$(load1) $(stamp) ====="
    timeout 2700 env GGML_GAUDI_REQUIRE_DEVICE=1 ./llama-cli \
        -m "$M27" -ngl 99 -c 20480 -n 96 --temp 0 --ignore-eos -st -p "$prompt" \
        > "$O" 2> "$E" < /dev/null
    local rc=$?
    say "  [$tag] rc=$rc out_bytes=$(wc -c < "$O" 2>/dev/null || echo 0) prompt_chars=$pchars load=$(load1) $(stamp)"
    grep -aE 'prompt eval time|eval time' "$E" 2>/dev/null | tail -2 | sed 's/^/   PERF /' | tee -a "$LOG"
    grep -aiE "$FAULT_RE" "$E" 2>/dev/null | head -3 | sed "s/^/   SIG[$tag] /" | tee -a "$LOG"
    if ! attest "$E"; then say "  !! $tag no hlthunk attestation (or MOCK)"; FAIL=1; return 1; fi
    local anchor reg respf
    anchor="$(anchor_of "$n")"
    if [ -z "$anchor" ]; then say "  !! $tag empty anchor"; FAIL=1; return 1; fi
    reg="$OUT/_reg_${tag}"; respf="$OUT/_resp_${tag}"
    tr -d '\r' < "$O" | strip | sed -n "/^> ${anchor}/, \$p" | grep -v '^\[ Prompt' > "$reg"
    tail -n +2 "$reg" | grep -vE '^\[ Prompt|^Exiting|^[[:space:]]*$' > "$respf"
    local rc2; rc2=$(wc -c < "$respf" 2>/dev/null || echo 0)
    sha256sum "$respf" 2>/dev/null | cut -c1-16 > "$OUT/sha_${tag}"
    say "  RESP_SHA_$tag=$(cat "$OUT/sha_${tag}" 2>/dev/null) region_bytes=$(wc -c < "$reg" 2>/dev/null || echo 0) resp_bytes=$rc2"
    say "  RESP_HEAD_$tag: $(head -c 200 "$respf" | tr '\n' ' ')"
    say "  RESP_TAIL_$tag: $(tail -c 240 "$respf" | tr '\n' ' ')"
    if [ "$rc2" -lt 8 ]; then say "  !! $tag response body ($rc2 B) too small -- EMPTY"; FAIL=1; return 1; fi
    return 0
}

first_diff_byte(){ # first_diff_byte <a> <b> -> 1-based offset of first difference
    # GNU cmp says "byte N", some builds say "char N"; accept either. If the
    # output has neither, return empty (caller falls back to hashes only).
    cmp "$1" "$2" 2>/dev/null | sed -E 's/.*(byte|char) ([0-9]+).*/\2/'
}

compare(){ # compare <n> : device vs host response bodies
    local n="$1" a="$OUT/_resp_p${n}_dev" b="$OUT/_resp_p${n}_host"
    if [ ! -s "$a" ] || [ ! -s "$b" ]; then say "  !! DIFF p$n: an empty response file -- cannot compare"; FAIL=1; return; fi
    if cmp -s "$a" "$b"; then
        say "  DIFF p$n: MATCH (identical response) sha=$(cat "$OUT/sha_p${n}_dev")"
        return
    fi
    local pos; pos=$(first_diff_byte "$a" "$b")
    case "$pos" in ''|*[!0-9]*) pos='';; esac
    say "  DIFF p$n: FIRST_DIVERGENCE at=${pos:-?} dev_sha=$(cat "$OUT/sha_p${n}_dev") host_sha=$(cat "$OUT/sha_p${n}_host")"
    local st=1; [ -n "$pos" ] && [ "$pos" -gt 15 ] && st=$((pos-15))
    say "    dev  @$pos: $(tail -c +$st "$a" | head -c 90 | tr '\n' ' ')"
    say "    host @$pos: $(tail -c +$st "$b" | head -c 90 | tr '\n' ' ')"
}

det_check(){ # det_check <n> : same-arm (device) determinism at this session
    local n="$1" a="$OUT/_resp_p${n}_dev" b="$OUT/_resp_p${n}_dev_2"
    if [ ! -s "$a" ] || [ ! -s "$b" ]; then say "  !! DET p$n: an empty repeat file"; FAIL=1; return; fi
    if cmp -s "$a" "$b"; then
        say "  DET p$n: device arm deterministic (dev==dev_2, sha=$(cat "$OUT/sha_p${n}_dev"))"
    else
        say "  !! DET p$n: device arm NONdeterministic (sha $(cat "$OUT/sha_p${n}_dev") vs $(cat "$OUT/sha_p${n}_dev_2"))"; FAIL=1
    fi
}

say "== h1219 quality battery rev=$REV host=$(hostname) nproc=$(nproc) $(stamp) =="
say "  $(grep MemTotal /proc/meminfo)  $(grep MemAvailable /proc/meminfo)  load1m=$(load1)"
say "  engine=llama-cli -st -c 20480 -n 96 --temp 0 --ignore-eos; dev=-kvo host=-nkvo; target_chars=$TARGET_CHARS"

if [ "$#" -eq 0 ]; then echo "usage: $0 <prompt#> [prompt# ...]" >&2; exit 2; fi
for n in "$@"; do
    case "$n" in 1|2|3|4|5) ;; *) echo "h1219: bad prompt index '$n' (1..5)" >&2; exit 2 ;; esac
    gen_arm "$n" dev  || say "  !! p$n device arm FAILED"
    if [ "$n" = 1 ]; then gen_arm "$n" dev 2 || say "  !! p$n device repeat FAILED"; fi
    gen_arm "$n" host || say "  !! p$n host arm FAILED"
    compare "$n"
    if [ "$n" = 1 ]; then det_check "$n"; fi
done

if [ "$FAIL" -ne 0 ]; then
    say "== h1219 DECISION: FAIL (see !! rows) rev=$REV =="
    say "H1219_COMPLETE rev=$REV fail=1"
    exit 1
fi
say "== h1219 DECISION: all arms attested, all responses non-empty rev=$REV =="
say "H1219_COMPLETE rev=$REV fail=0"
exit 0
