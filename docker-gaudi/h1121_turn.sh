#!/bin/bash
# h1121 -- the 16K end-to-end turn wall: ONE process, ONE 27B load, a real
# ~16K-token fill + 128-token generation, wall-timed.
#
# Plan: h1121-16k-turn-wall.md (items 0-2). h1119 wrote the 16K turn ledger as
# 248.4 s fill + n/3.27 s decode = 287.5 s at n=128, but it is a SUM of two
# llama-bench rows from two processes; no single-process 16K turn exists. This
# script measures that missing term: one llama-cli invocation that loads the
# 27B once, fills a ~16K-token prompt, then generates 128 tokens.
#
# DECISION (pre-registered): t_turn = t_fill + t_gen.
#   t_turn inside 230-345 s (287.5 s +/-20 %)  -> the ledger is CONFIRMED.
#   t_turn outside                              -> the cross-container sum is
#                                                  WRONG; name the term.
#
# Measurement mechanism (why the split exists at this rev): at 8595d98b8 the
# NEW llama-cli (tools/cli) spawns an in-process llama-server and, for -st,
# prints only the aggregate [ Prompt: X t/s | Generation: Y t/s ] line -- it
# does NOT print per-token ms. The server's INFO print_timings() (server-
# context.cpp:750) DOES print the deterministic split:
#     prompt eval time = <fill_ms>  ms / <N> tokens (... tokens per second)
#     eval time        = <gen_ms>   ms / <M> tokens (... tokens per second)
#     total time       = <turn_ms>  ms / <N+M> tokens
# It is gated only by log verbosity (SLT_INF = INFO=3). So we add `-lv 3`
# alone: it does not touch the model, the load, the prompt, or generation --
# only log verbosity -- and it is what makes the ledger's own terms readable.
# t_fill == prompt eval time, t_gen == eval time, t_turn == total time: the
# exact h1119 ledger terms, now from ONE process. A full-process wall (date
# stamps around llama-cli) is also printed; it additionally carries model load
# + templating + HTTP + streaming, so (proc_wall - t_turn) is the load/host
# overhead, reported but not used for the decision.
#
# Invariants honoured (plan traps): -nkvo is a BARE boolean (no trailing `1`);
# -c 16640 is mandatory (without -c the 27B sizes host KV to the full trained
# ctx and OOMs the 14 GB host -- the 27B is hybrid: 16 attn layers, ~1 GiB KV
# at 16K); --no-warmup + -st keep exactly one turn; --temp 0 is deterministic.
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi). The driver
# docker-gaudi/run_device.sh ships build_gaudi/ only, so a COPY of this file
# lives in build_gaudi/ (h347: a docker-gaudi script is NOT shipped).
# Usage (host): ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#                   -- bash h1121_turn.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h1121: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h1121_turn.$REV.log"
RAW="$OUT/h1121_turn_raw.$REV.log"
: > "$LOG"

M27=models/Qwen3.8-27B-q4.gguf
P16K=/tmp/p16k.txt
NC=16640        # total ctx: ~16k prompt + 128 gen fits with margin
NGEN=128        # decode span the ledger prices
NDEC=15800      # 'the ' repetitions -> ~1 token each (BPE-robust) ~ 15800 tokens

FAULT_RE='request \([0-9]+ tokens\) exceeds the available context size|no usable device|upload failed|spilling|segmentation|double free|abort|terminate called'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }
say()   { echo "$@" | tee -a "$LOG"; }

say "== h1121 16K turn wall  rev=$REV  one process, one 27B load =="
say "  $(stamp)"

[ -f "$M27" ] || { say "!! missing model $M27"; exit 1; }
command -v python3 >/dev/null 2>&1 && say "  python3 present (unused; split comes from server print_timings)"

# --- item 0: the apparatus -- a ~16K-token prompt file ---------------------
# Repeated 'the ' tokenises to ~1 token per word in any English-capable BPE
# (Qwen included), so the fill length is predictable without a tokenizer load.
# The actual prompt token count is read back from `prompt eval time = ... / N`.
awk -v n="$NDEC" 'BEGIN{for(i=0;i<n;i++) printf "the "; print ""}' > "$P16K"
say "  prompt: $P16K  bytes=$(wc -c < "$P16K")  words=$NDEC  (target ~16k tokens)"

# --- item 1: the wall -- ONE llama-cli turn -------------------------------
t0=$(date +%s.%N)
./llama-cli -m "$M27" -ngl 99 -nkvo -f "$P16K" -n "$NGEN" -c "$NC" \
            --no-warmup -st -lv 3 --temp 0 \
            > "$RAW" 2>&1
rc=$?
t1=$(date +%s.%N)
proc_ms=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", (b-a)*1000}')
say "[turn] llama-cli rc=$rc  proc_wall=${proc_ms} ms  ($(awk -v m="$proc_ms" 'BEGIN{printf "%.2f s", m/1000}'))  $(stamp)"

if grep -Eq "$FAULT_RE" "$RAW"; then
    say "!! FAULT signature in raw log:"; grep -aE "$FAULT_RE" "$RAW" | tail -5 | sed 's/^/   /' | tee -a "$LOG"
fi

# --- item 2: parse the deterministic split -------------------------------
say "--- raw -st evidence (first token gap line, rates, print_timings) ---"
grep -aE 'prompt processing,|n_gen =|Prompt: .*t/s [|] Generation|prompt eval time =|eval time =|total time =' \
    "$RAW" | tail -12 | sed 's/^/   /' | tee -a "$LOG"

# NB the print_timings lines carry the server log prefix
# ("... I slot print_timing: id  0 | task 0 | <the timing>"), so match on the
# "| <timing>" portion, not on ^-anchored text (the h1121 first run showed the
# prefix defeats `^ *eval time =`; fill matched only because it was unanchored).
fill_line="$(grep -aE 'print_timing:.*\| *prompt eval time =' "$RAW" | tail -1)"
gen_line="$( grep -aE 'print_timing:.*\| *eval time ='        "$RAW" | tail -1)"
tot_line="$( grep -aE 'print_timing:.*\| *total time ='       "$RAW" | tail -1)"

fill_ms="$(printf '%s\n' "$fill_line" | sed -nE 's/.*= *([0-9.]+) ms.*/\1/p')"
fill_n="$( printf '%s\n' "$fill_line" | sed -nE 's|.*/ *([0-9]+) tokens.*|\1|p')"
gen_ms="$(  printf '%s\n' "$gen_line"  | sed -nE 's/.*= *([0-9.]+) ms.*/\1/p')"
gen_n="$(   printf '%s\n' "$gen_line"  | sed -nE 's|.*/ *([0-9]+) tokens.*|\1|p')"
turn_ms="$( printf '%s\n' "$tot_line"  | sed -nE 's/.*= *([0-9.]+) ms.*/\1/p')"
rates="$(   grep -aE 'Prompt: .*t/s [|] Generation' "$RAW" | tail -1 | sed 's/^ *//')"

say "--- split ---"
if [ -n "$fill_ms" ] && [ -n "$gen_ms" ]; then
    awk -v f="$fill_ms" -v fn="$fill_n" -v g="$gen_ms" -v gn="$gen_n" -v pw="$proc_ms" -v rt="$rates" '
      BEGIN {
        t = f + g;
        printf "  t_fill = %8.1f ms  (%5d prompt tokens, %.2f t/s)\n", f, fn, (fn>0 ? fn/f*1000 : 0);
        printf "  t_gen  = %8.1f ms  (%5d gen tokens,    %.2f t/s)\n", g, gn, (gn>0 ? gn/g*1000 : 0);
        printf "  t_turn = %8.1f ms  (= t_fill + t_gen; the ledger terms, ONE process)\n", t;
        printf "  proc_wall = %d ms  -> load+host gap = %d ms (proc_wall - t_turn)\n", pw, pw - t;
        if (rt != "") printf "  cli_rates: %s\n", rt;
        printf "  ledger: 287.5 s  (248.4 fill + 38.7 decode)\n";
        if (t >= 230000 && t <= 345000) {
          printf "  VERDICT: t_turn %.1f s is INSIDE 230-345 s -> h1119 ledger CONFIRMED; caveat discharged\n", t/1000;
        } else {
          printf "  VERDICT: t_turn %.1f s is OUTSIDE 230-345 s (off %.1f%%) -> cross-container sum WRONG; name the term\n", t/1000, (t-287500)/287500*100;
        }
      }' | sed 's/^/ /' | tee -a "$LOG"
else
    say "  SPLIT NOT SEPARABLE: print_timings lines not found (rc=$rc); wall is one number = ${proc_ms} ms"
    say "  last raw lines:"; tail -15 "$RAW" | sed 's/^/   /' | tee -a "$LOG"
fi

say "  raw log: $RAW"
say "== h1121 done rc=$rc =="
exit "$rc"
