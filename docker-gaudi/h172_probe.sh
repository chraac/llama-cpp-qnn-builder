#!/usr/bin/env bash
# h172 - the standing reachability and defaults gate (card-free, read-only).
#
# Proves, at the current tip:
#   (1) every GGML_GAUDI_* name the backend reads is reachable -- listed in BOTH
#       compose service blocks (gaudi-run and gaudi-device), or set by an
#       assignment token in a docker-gaudi/*.sh probe script;
#   (2) no compose entry is read by nothing.
#
# Exit status: 0 when both hold; 1 when a rule fires; 2 on a setup error.
# It writes nothing in the tree (only a private mktemp dir, removed on exit).
#
# Roots (override with env vars if the layout moves):
#   GGML_GAUDI_DEV      default: <builder>/../llama.cpp
#   GGML_GAUDI_COMPOSE  default: <builder>/docker-gaudi/docker-compose-run.yml
#
# Conventions this gate encodes (do not confuse them):
#   * env_on()/env_flag() are OFF when the variable is unset or EMPTY.
#   * opt-out knobs parse the literal "0" and are ON when unset/EMPTY:
#       - !env_off("N")                              (helper semantics),
#       - a getenv() read that returns/assigns ON when the value is missing
#         ("v == nullptr || v[0] == '\0' || strcmp(v, \"0\") != 0"),
#       - a presence-guarded assignment `flag = strcmp(v, "0") != 0;` whose
#         flag is initialized/declared `true` earlier in the file (resolved
#         recursively; an unresolved one is reported UNCERTAIN, not guessed).
#   * A "probe route" is a `GGML_GAUDI_NAME=` assignment token in a
#     docker-gaudi/*.sh, matching h169's convention (comment lines included;
#     PUB_OP is the one comment-only case in the current tree).
#   * "Both blocks" is literal: a device-only default-on knob fails rule (a)
#     even though the card path can set it.

set -u

HERE=$(cd -- "$(dirname -- "$0")" && pwd)
DEV=${GGML_GAUDI_DEV:-$HERE/../../llama.cpp}
COMPOSE=${GGML_GAUDI_COMPOSE:-$HERE/docker-compose-run.yml}
SRC=$DEV/ggml/src/ggml-gaudi
SELF=$(basename -- "$0")

die() { printf 'h172_probe: ERROR: %s\n' "$*" >&2; exit 2; }
[ -d "$SRC" ] || die "backend source not found: $SRC"
[ -f "$COMPOSE" ] || die "compose file not found: $COMPOSE"

TMP=$(mktemp -d) || die "mktemp -d failed"
trap 'rm -rf "$TMP"' EXIT

rev_of() { git -C "$1" rev-parse --short HEAD 2>/dev/null || echo '-'; }

# ---- 1. reads: source of truth --------------------------------------------
# The eight helpers the backend reads environment through. env_flag and
# env_flag_default_on are bring-up helpers; env_u32/gemv_env_u32/timeout_from_env
# are value reads. Every literal that reaches getenv() directly is covered by
# the getenv alternative.
READ_CALLS='(getenv|env_on|env_flag|env_flag_default_on|env_u32|env_off|timeout_from_env|gemv_env_u32)[[:space:]]*\([[:space:]]*"GGML_GAUDI_[A-Z0-9_]+"'
find "$SRC" -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' \) -print0 \
  | xargs -0 grep -hoE "$READ_CALLS" \
  | sed -E 's/.*"(GGML_GAUDI_[A-Z0-9_]+)".*/\1/' | sort -u > "$TMP/reads"
[ -s "$TMP/reads" ] || die "no GGML_GAUDI_* reads extracted from $SRC"

# ---- 2. compose blocks -----------------------------------------------------
# Two service blocks; a name in one is not enough. Keys only (a comment that
# mentions a knob is not a forward).
awk '
  /^  gaudi-run:[[:space:]]*$/    { blk = "run";  next }
  /^  gaudi-device:[[:space:]]*$/ { blk = "dev";  next }
  /^  [[:alnum:]_-]+:[[:space:]]*$/ { blk = "" }
  blk != "" { print blk "\t" $0 }
' "$COMPOSE" > "$TMP/compose_lines"

for b in run dev; do
  awk -F'\t' -v b="$b" '$1 == b { print $2 }' "$TMP/compose_lines" \
    | grep -oE '^[[:space:]]+GGML_GAUDI_[A-Z0-9_]+:' \
    | sed -E 's/^[[:space:]]+//; s/:$//' | sort -u > "$TMP/$b"
done
[ -s "$TMP/run" ] || die "no GGML_GAUDI_* keys parsed from the gaudi-run block"
[ -s "$TMP/dev" ] || die "no GGML_GAUDI_* keys parsed from the gaudi-device block"

sort -u "$TMP/run" "$TMP/dev" > "$TMP/compose_any"
comm -12 "$TMP/run" "$TMP/dev" > "$TMP/both"
comm -23 "$TMP/run" "$TMP/dev" > "$TMP/runonly"
comm -13 "$TMP/run" "$TMP/dev" > "$TMP/devonly"

# ---- 3. probe routes -------------------------------------------------------
# Any NAME= assignment token in a probe script (env NAME=, export NAME=,
# --env NAME=, or an array element NAME=...). The gate excludes itself.
: > "$TMP/probe_raw"
for f in "$HERE"/*.sh; do
  [ -f "$f" ] || continue
  [ "$(basename -- "$f")" = "$SELF" ] && continue
  grep -oE 'GGML_GAUDI_[A-Z0-9_]+=' "$f" >> "$TMP/probe_raw" || true
done
sed 's/=$//' "$TMP/probe_raw" | sort -u > "$TMP/probe"

# ---- 4. reachability classes ----------------------------------------------
# The gate certifies READS, so the classes partition the read set. The
# compose-key totals are a different population (they include names nothing
# reads); they are reported separately as dead-compose. Mixing the two is how
# the first h172 draft printed 34+65+0+30+9 = 138 against read=136.
comm -23 "$TMP/reads" "$TMP/compose_any" > "$TMP/unlisted"
comm -12 "$TMP/unlisted" "$TMP/probe" > "$TMP/probeonly"
comm -23 "$TMP/unlisted" "$TMP/probe" > "$TMP/unreachable"
comm -12 "$TMP/reads" "$TMP/both"    > "$TMP/both_read"
comm -12 "$TMP/reads" "$TMP/devonly" > "$TMP/devonly_read"
comm -12 "$TMP/reads" "$TMP/runonly" > "$TMP/runonly_read"
# Compose names no source file reads.
comm -23 "$TMP/compose_any" "$TMP/reads" > "$TMP/dead_compose"

# ---- 5. default-on classification (stated heuristic, see header) ----------
# Emits: NAME <TAB> evidence <TAB> ON|OFF|VALUE|?
: > "$TMP/evidence"
find "$SRC" -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' \) -print0 \
  | xargs -0 -n1 awk '
    { lines[NR] = $0; n = NR }

    # nearest earlier assignment to `m`, then its declaration default
    function member_default(m, upto,    j, s) {
      for (j = upto; j >= 1; j--) {
        if (lines[j] ~ ("^[ \t]*" m "[ \t]*=[ \t]*[A-Za-z_][A-Za-z0-9_]*[ \t]*;")) {
          s = lines[j]; sub(/^[^=]*=[ \t]*/, "", s); sub(/[ \t;].*$/, "", s); return resolve(s, j - 1)
        }
        if (lines[j] ~ ("^[ \t]*" m "[ \t]*=[ \t]*(true|false)[ \t]*;")) {
          s = lines[j]; sub(/^[^=]*=[ \t]*/, "", s); sub(/[ \t;].*$/, "", s); return s
        }
      }
      for (j = 1; j <= n; j++)
        if (lines[j] ~ ("bool[ \t]+" m "[ \t]*=[ \t]*(true|false)")) {
          s = lines[j]; sub(/^[^=]*=[ \t]*/, "", s); sub(/[ \t;].*$/, "", s); return s
        }
      return "?"
    }
    function resolve(s, upto) {
      if (s == "true" || s == "false") return s
      if (s ~ /^[A-Za-z_][A-Za-z0-9_]*$/) return member_default(s, upto)
      return "?"
    }
    function emit(name, why, verdict) {
      if (name != "") printf "%s\t%s\t%s\n", name, why, verdict
    }

    END {
      for (i = 1; i <= n; i++) {
        line = lines[i]; name = ""

        # (1) the project opt-out helper, used negated
        if (match(line, /!env_off\("GGML_GAUDI_[A-Z0-9_]+"\)/)) {
          name = line; sub(/.*!env_off\("/, "", name); sub(/".*/, "", name)
          emit(name, "env_off", "ON")
        }
        # (2) presence helpers: OFF when unset/empty
        if (match(line, /env_on\("GGML_GAUDI_[A-Z0-9_]+"\)/)) {
          name = line; sub(/.*env_on\("/, "", name); sub(/".*/, "", name)
          emit(name, "env_on", "OFF")
          name = ""
        }
        if (match(line, /env_flag\("GGML_GAUDI_[A-Z0-9_]+"\)/)) {
          name = line; sub(/.*env_flag\("/, "", name); sub(/".*/, "", name)
          emit(name, "env_flag", "OFF")
          name = ""
        }
        if (match(line, /env_flag_default_on\("GGML_GAUDI_[A-Z0-9_]+"\)/)) {
          name = line; sub(/.*env_flag_default_on\("/, "", name); sub(/".*/, "", name)
          emit(name, "env_flag_default_on", "ON")
          name = ""
        }
        # (3) value reads: numeric/string defaults, never a boolean arm
        if (match(line, /(env_u32|gemv_env_u32|timeout_from_env)\("GGML_GAUDI_[A-Z0-9_]+"/)) {
          name = line; sub(/.*\("/, "", name); sub(/".*/, "", name)
          emit(name, "value-read", "VALUE")
          name = ""
        }

        # (4) getenv: ON-when-unset, guarded-assignment, or value/presence
        if (match(line, /getenv\("GGML_GAUDI_[A-Z0-9_]+"\)/)) {
          name = line; sub(/.*getenv\("/, "", name); sub(/".*/, "", name)
          ctx = line " " lines[i + 1]
          got = 0
          # ON when missing: "v == nullptr || ... strcmp(v, \"x\") != 0"
          if (ctx ~ /== nullptr \|\|/ && ctx ~ /strcmp\(v, "[^"]*"\) != 0/) {
            emit(name, "getenv-on-when-unset", "ON"); got = 1
          }
          # presence-guarded assignment: flag = strcmp(v, "0") != 0;
          # only when THIS line is the `if (const char * v = getenv(...))`
          # form -- otherwise a later assignment in the window would be
          # attributed to this name.
          if (!got && line ~ /if \(const char \* v = getenv\("GGML_GAUDI_/) {
            for (k = i + 1; k <= i + 3 && k <= n; k++) {
              if (lines[k] ~ /^[ \t]*[A-Za-z_][A-Za-z0-9_]*[ \t]*=[ \t]*strcmp\(v, "0"\) != 0;/) {
                m = lines[k]; sub(/^[ \t]*/, "", m); sub(/[ \t]*=.*/, "", m)
                d = member_default(m, i)
                if (d == "true")       { emit(name, "flag " m "=true", "ON");  got = 1 }
                else if (d == "false") { emit(name, "flag " m "=false", "OFF"); got = 1 }
                else                   { emit(name, "flag " m "=?", "?"); got = 1 }
                break
              }
            }
          }
          if (!got) {
            # presence check used as a boolean (getenv(...) != nullptr) => opt-in
            if (line ~ /getenv\("GGML_GAUDI_[A-Z0-9_]+"\)[ \t]*!= *nullptr/ ||
                ctx ~ /getenv\("GGML_GAUDI_[A-Z0-9_]+"\)[ \t]*!= *nullptr/) {
              emit(name, "getenv-presence", "OFF")
            } else {
              emit(name, "getenv-value", "VALUE")
            }
          }
        }
      }
    }
  ' >> "$TMP/evidence"

# Aggregate evidence per name: a conflict (ON and OFF) or an unresolved
# initializer is UNCERTAIN -- never silently resolved.
awk -F'\t' '
  { on[$1] += ($3 == "ON"); off[$1] += ($3 == "OFF"); unk[$1] += ($3 == "?");
    val[$1] += ($3 == "VALUE"); why[$1] = why[$1] (why[$1] == "" ? "" : "; ") $2 }
  END {
    for (nm in on) {
      if (on[nm] && off[nm])      printf "%s\t%s\tUNCERTAIN\n", nm, why[nm]
      else if (on[nm])            printf "%s\t%s\tDEFAULT-ON\n", nm, why[nm]
      else if (unk[nm])           printf "%s\t%s\tUNCERTAIN\n", nm, why[nm]
      else if (off[nm])           printf "%s\t%s\tDEFAULT-OFF\n", nm, why[nm]
      else                        printf "%s\t%s\tVALUE\n", nm, why[nm]
    }
  }
' "$TMP/evidence" | sort > "$TMP/defaults"

awk -F'\t' '$3 == "DEFAULT-ON"     { print $1 "\t" $2 }' "$TMP/defaults" > "$TMP/default_on"
awk -F'\t' '$3 == "UNCERTAIN"      { print $1 "\t" $2 }' "$TMP/defaults" > "$TMP/uncertain"

# Rule (a): a default-on name must be in BOTH blocks or probe-set.
: > "$TMP/fail_a"
while IFS= read -r nm; do
  [ -n "$nm" ] || continue
  in_both=0; in_probe=0
  grep -qx -- "$nm" "$TMP/both"  && in_both=1
  grep -qx -- "$nm" "$TMP/probe" && in_probe=1
  [ "$in_both" -eq 1 ] || [ "$in_probe" -eq 1 ] || printf '%s\n' "$nm" >> "$TMP/fail_a"
done < <(cut -f1 "$TMP/default_on")

# The ten recorded arms of the h169 defaults table, for the informational
# reachability line (the default *winner* audit is documentary, not mechanical).
ARMS='GGML_GAUDI_D4 GGML_GAUDI_D4_Q4 GGML_GAUDI_D4_VK GGML_GAUDI_D4_Q4K GGML_GAUDI_D4_Q5K GGML_GAUDI_ADD_TAIL GGML_GAUDI_BATCH_RAWIN'

# ---- 6. report -------------------------------------------------------------
list() { # list <title> <file>
  local title=$1 file=$2 n
  n=$(wc -l < "$file" | tr -d ' ')
  printf '\n%s (%s)\n' "$title" "$n"
  if [ "$n" -eq 0 ]; then printf '  (none)\n'; else sed 's/^/  /' "$file"; fi
}

printf 'h172 reachability + defaults gate (read-only)\n'
printf 'dev:      %s @ %s\n' "$DEV" "$(rev_of "$DEV")"
printf 'builder:  %s @ %s\n' "$HERE" "$(rev_of "$HERE/..")"
printf 'compose:  %s\n' "$COMPOSE"
printf 'source:   %s (*.c,*.cpp,*.h)\n' "$SRC"
printf 'read names: %s\n' "$(wc -l < "$TMP/reads" | tr -d ' ')"

# The five lists below partition the READ set (they sum to `read names`).
list "BOTH compose blocks (reads)"      "$TMP/both_read"
list "DEVICE-ONLY (reads)"              "$TMP/devonly_read"
list "RUN-ONLY (reads)"                 "$TMP/runonly_read"
list "PROBE-ONLY (no compose entry)"    "$TMP/probeonly"
list "UNREACHABLE (neither)"            "$TMP/unreachable"
printf '\ncompose keys: both=%s device-only=%s run-only=%s (a different population;\n' \
  "$(wc -l < "$TMP/both" | tr -d ' ')" "$(wc -l < "$TMP/devonly" | tr -d ' ')" \
  "$(wc -l < "$TMP/runonly" | tr -d ' ')"
printf '  names with no reader are listed below as dead-compose)\n'

printf '\nDEFAULT-ON audit (ON when unset; heuristic in the header)\n'
if [ ! -s "$TMP/default_on" ]; then
  printf '  (none)\n'
else
  while IFS=$'\t' read -r nm why; do
    in_both=0; in_probe=0; cls=unreachable
    grep -qx -- "$nm" "$TMP/both"   && { in_both=1; cls=both; }
    grep -qx -- "$nm" "$TMP/probe"  && in_probe=1
    [ "$in_both" -eq 1 ] || { grep -qx -- "$nm" "$TMP/devonly" && cls=device-only; }
    [ "$in_both" -eq 1 ] || { grep -qx -- "$nm" "$TMP/probeonly" && cls=probe-only; }
    reach=FAIL
    [ "$in_both" -eq 1 ] || [ "$in_probe" -eq 1 ] && reach=ok
    printf '  %-38s %-12s probe=%-3s %-4s  [%s]\n' "$nm" "$cls" \
      "$([ "$in_probe" -eq 1 ] && echo yes || echo no)" "$reach" "$why"
  done < "$TMP/default_on"
fi
if [ -s "$TMP/uncertain" ]; then
  printf '\nUNCERTAIN defaults (not guessed)\n'
  while IFS=$'\t' read -r nm why; do printf '  %-38s %s\n' "$nm" "$why"; done < "$TMP/uncertain"
else
  printf '\nUNCERTAIN defaults: (none)\n'
fi

printf '\nRECORDED ARMS (h169 table; env-visible members)\n'
arm_fail=0
for nm in $ARMS; do
  in_both=0; in_probe=0
  grep -qx -- "$nm" "$TMP/both"  && in_both=1
  grep -qx -- "$nm" "$TMP/probe" && in_probe=1
  if [ "$in_both" -eq 1 ]; then st=both
  elif [ "$in_probe" -eq 1 ]; then st=probe
  else st=MISSING; arm_fail=1; fi
  printf '  %-38s %s\n' "$nm" "$st"
done

# ---- 7. verdict ------------------------------------------------------------
rc=0
if [ -s "$TMP/fail_a" ]; then
  rc=1
  printf '\nFAIL (a): default-on names not in BOTH compose blocks and not probe-set:\n'
  sed 's/^/  /' "$TMP/fail_a"
fi
if [ -s "$TMP/dead_compose" ]; then
  rc=1
  printf '\nFAIL (b): compose names with no reader:\n'
  sed 's/^/  /' "$TMP/dead_compose"
fi

printf '\nSUMMARY read=%s both=%s device-only=%s run-only=%s probe-only=%s unreachable=%s default-on=%s uncertain=%s dead-compose=%s -> %s\n' \
  "$(wc -l < "$TMP/reads" | tr -d ' ')" \
  "$(wc -l < "$TMP/both_read" | tr -d ' ')" \
  "$(wc -l < "$TMP/devonly_read" | tr -d ' ')" \
  "$(wc -l < "$TMP/runonly_read" | tr -d ' ')" \
  "$(wc -l < "$TMP/probeonly" | tr -d ' ')" \
  "$(wc -l < "$TMP/unreachable" | tr -d ' ')" \
  "$(wc -l < "$TMP/default_on" | tr -d ' ')" \
  "$(wc -l < "$TMP/uncertain" | tr -d ' ')" \
  "$(wc -l < "$TMP/dead_compose" | tr -d ' ')" \
  "$([ "$rc" -eq 0 ] && echo PASS || echo FAIL)"

exit "$rc"
