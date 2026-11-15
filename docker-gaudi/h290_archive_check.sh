#!/usr/bin/env bash
# h290_archive_check.sh -- text-only preservation proof for the h290 move
# (mme-code-research.md 756-1890 / §11.29-§11.52 -> mme-code-research-archive.md).
#
# Checks: manifest, per-section md5s, pointer block, reconstruction against the
# old record from git, retained ranges, archive append, arithmetic, reference
# sweep. No card, no build, no container.
#
# Usage: h290_archive_check.sh [plans_root] [old_rev]
#   plans_root  default: <this-script>/../../agent-plans
#   old_rev     default: HEAD (must still hold the pre-move files)
set -u

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PLANS=${1:-$(cd "$SELF_DIR/../.." && pwd)/agent-plans}
OLD_REV=${2:-HEAD}
GAUDI="$PLANS/llama.cpp/gaudi"
REC="$GAUDI/mme-code-research.md"
ARC="$GAUDI/mme-code-research-archive.md"
PROG="$GAUDI/ggml-gaudi-progress.md"

# Frozen manifest (measured at hand-off; see the h290 record).
OLD_REC_MD5=9ed6e05662a802fb0cec85fb640742ea
OLD_REC_LINES=2795
OLD_ARC_BLOB_MD5=c2e66ee81287ee3e252cf2c7b3233dca   # git blob, LF canonical
OLD_ARC_LINES=2214
OLD_ARC_WT_MD5=a7a7bc7534ebef3204b05333945c3582     # worktree pre-edit (mixed EOL)
OLD_ARC_WT_BYTES=137207
OLD_ARC_WT_CR=1772
BLOCK_START=756
BLOCK_END=1890
BLOCK_LINES=1135
BLOCK_MD5=4f8d8ffc0da1c4451923b3fe740839f0
POINTER_LINES=25
NEW_REC_MD5=10f98be100202e4a73ceb414c08cb582
NEW_REC_LINES=1685
NEW_ARC_MD5=01ebd40674c27a866c41f96eae9eaa61
NEW_ARC_LINES=3356
APPEND_LINES=7

FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
md5of() { md5sum "$1" | cut -d' ' -f1; }
lines() { wc -l < "$1" | tr -d ' '; }
bytes() { wc -c < "$1" | tr -d ' '; }
crs() { tr -cd '\r' < "$1" | wc -c | tr -d ' '; }

[ -f "$REC" ] || { echo "missing $REC" >&2; exit 1; }
[ -f "$ARC" ] || { echo "missing $ARC" >&2; exit 1; }
TMP=$(mktemp -d) || exit 1
trap 'rm -rf "$TMP"' EXIT

echo "== h290 archive move -- preservation proof =="
echo "plans root: $PLANS"
echo "old rev:    $OLD_REV"
echo

echo "-- manifest --"
git -C "$PLANS" show "$OLD_REV:llama.cpp/gaudi/mme-code-research.md" > "$TMP/old_rec.md" 2>/dev/null \
  || { echo "cannot read old record from $OLD_REV" >&2; exit 1; }
git -C "$PLANS" show "$OLD_REV:llama.cpp/gaudi/mme-code-research-archive.md" > "$TMP/old_arc_blob.md" 2>/dev/null \
  || { echo "cannot read old archive from $OLD_REV" >&2; exit 1; }
printf 'old record (git %s)          md5=%s lines=%s\n' "$OLD_REV" "$(md5of "$TMP/old_rec.md")" "$(lines "$TMP/old_rec.md")"
printf 'new record (worktree)        md5=%s lines=%s\n' "$(md5of "$REC")" "$(lines "$REC")"
printf 'old archive git blob (LF)    md5=%s lines=%s bytes=%s\n' "$(md5of "$TMP/old_arc_blob.md")" "$(lines "$TMP/old_arc_blob.md")" "$(bytes "$TMP/old_arc_blob.md")"
printf 'old archive worktree frozen  md5=%s lines=%s bytes=%s cr=%s\n' "$OLD_ARC_WT_MD5" "$OLD_ARC_LINES" "$OLD_ARC_WT_BYTES" "$OLD_ARC_WT_CR"
printf 'new archive worktree         md5=%s lines=%s bytes=%s cr=%s\n' "$(md5of "$ARC")" "$(lines "$ARC")" "$(bytes "$ARC")" "$(crs "$ARC")"
echo
[ "$(md5of "$TMP/old_rec.md")" = "$OLD_REC_MD5" ] && pass "old record md5 matches the frozen manifest" || fail "old record md5 drift"
[ "$(lines "$TMP/old_rec.md")" = "$OLD_REC_LINES" ] && pass "old record line count matches" || fail "old record line count drift"
[ "$(md5of "$TMP/old_arc_blob.md")" = "$OLD_ARC_BLOB_MD5" ] && pass "old archive git-blob md5 matches" || fail "old archive blob md5 drift"
[ "$(md5of "$REC")" = "$NEW_REC_MD5" ] && pass "new record md5 matches the post-move manifest" || fail "new record md5 unexpected"
[ "$(lines "$REC")" = "$NEW_REC_LINES" ] && pass "new record line count matches" || fail "new record line count unexpected"
[ "$(md5of "$ARC")" = "$NEW_ARC_MD5" ] && pass "new archive worktree md5 matches the post-move manifest" || fail "new archive md5 unexpected"
[ "$(lines "$ARC")" = "$NEW_ARC_LINES" ] && pass "new archive line count matches" || fail "new archive line count unexpected"
echo

echo "-- block and sections (old record $BLOCK_START-$BLOCK_END) --"
sed -n "${BLOCK_START},${BLOCK_END}p" "$TMP/old_rec.md" > "$TMP/block.md"
printf 'block md5=%s lines=%s\n' "$(md5of "$TMP/block.md")" "$(lines "$TMP/block.md")"
[ "$(md5of "$TMP/block.md")" = "$BLOCK_MD5" ] && pass "block md5 matches" || fail "block md5 drift"
[ "$(lines "$TMP/block.md")" = "$BLOCK_LINES" ] && pass "block line count matches" || fail "block line count drift"
[ "$(sed -n "${BLOCK_START}p" "$TMP/old_rec.md" | grep -c '^\*\*11\.29 ')" = 1 ] && pass "old line $BLOCK_START is the §11.29 label" || fail "old block start is not §11.29"
[ -z "$(sed -n "$((BLOCK_END + 1))p" "$TMP/old_rec.md" | tr -d '\r')" ] && pass "old line $((BLOCK_END + 1)) is blank (block end boundary)" || fail "block end boundary moved"
sed -n "$((BLOCK_END + 2))p" "$TMP/old_rec.md" | grep -q '§11\.53-§11\.56 archived' && pass "old line $((BLOCK_END + 2)) is the §11.53-§11.56 pointer" || fail "§11.53-§11.56 pointer moved"

mapfile -t LABELS < <(awk -v s="$BLOCK_START" -v e="$BLOCK_END" 'NR>=s && NR<=e && /^\*\*11\./ {print NR}' "$TMP/old_rec.md")
[ "${#LABELS[@]}" = "$POINTER_LINES" ] && pass "block has $POINTER_LINES section labels" || fail "block label count ${#LABELS[@]} != $POINTER_LINES"
declare -A EXPECT=()
while read -r k v; do EXPECT[$k]=$v; done <<'EOF'
11.29 70
11.30 29
11.31 57
11.32 53
11.33 58
11.34 50
11.35 48
11.35a 11
11.36 24
11.37 35
11.38 36
11.39 30
11.40 40
11.41 71
11.42 72
11.43 71
11.44 36
11.45 52
11.46 41
11.47 32
11.48 53
11.49 32
11.50 44
11.51 63
11.52 27
EOF
SUM=0
for i in "${!LABELS[@]}"; do
  s=${LABELS[$i]}
  if [ $((i + 1)) -lt ${#LABELS[@]} ]; then e=$((${LABELS[$((i + 1))]} - 1)); else e=$BLOCK_END; fi
  tok=$(sed -n "${s}p" "$TMP/old_rec.md" | sed -E 's/^\*\*//; s/ .*//')
  n=$((e - s + 1)); SUM=$((SUM + n))
  md=$(sed -n "${s},${e}p" "$TMP/old_rec.md" | md5sum | cut -d' ' -f1)
  printf '  %-8s lines=%-4s md5=%s\n' "$tok" "$n" "$md"
  [ "${EXPECT[$tok]:-x}" = "$n" ] && pass "$tok line count $n" || fail "$tok line count $n != ${EXPECT[$tok]:-?}"
done
[ "$SUM" = "$BLOCK_LINES" ] && pass "section line counts sum to $BLOCK_LINES" || fail "section sum $SUM != $BLOCK_LINES"
echo

echo "-- pointer block --"
PSTART=$(grep -n '^> \*\*§11\.29 archived' "$REC" | cut -d: -f1)
PEND=$(grep -n '^> \*\*§11\.52 archived' "$REC" | cut -d: -f1)
[ -n "$PSTART" ] && [ -n "$PEND" ] && pass "pointer block found: lines $PSTART-$PEND" || fail "pointer block not found"
grep '^> \*\*§11\.' "$REC" | sed -E 's/^> \*\*§(11\.[0-9]+[a-z]?).*/\1/' > "$TMP/ptr_tokens.txt"
sed -n "${PSTART},${PEND}p" "$REC" | grep -c '^> \*\*§11\.[0-9]' | grep -qx "$POINTER_LINES" \
  && pass "exactly $POINTER_LINES pointer lines in $PSTART-$PEND" || fail "pointer line count is not $POINTER_LINES"
mapfile -t MOVED_TOKENS < <(awk -v s="$BLOCK_START" -v e="$BLOCK_END" 'NR>=s && NR<=e && /^\*\*11\./ {print}' "$TMP/old_rec.md" | sed -E 's/^\*\*//; s/ .*//')
printf '%s\n' "${MOVED_TOKENS[@]}" > "$TMP/moved_tokens.txt"
sed -n "${PSTART},${PEND}p" "$REC" | sed -E 's/^> \*\*§(11\.[0-9]+[a-z]?).*/\1/' > "$TMP/ptr_moved.txt"
cmp -s "$TMP/moved_tokens.txt" "$TMP/ptr_moved.txt" && pass "pointer order is 11.29 .. 11.52 (35a included), no renumbering" || fail "pointer order/renumbering mismatch"
awk -v p="$PSTART" 'NR<p && /^> \*\*§11\.(29|3[0-9]|4[0-9]|5[0-2])/ {bad=1} END{exit bad}' "$REC" \
  && pass "no moved-section pointer before the block" || fail "stray moved pointer before line $PSTART"
echo

echo "-- reconstruction --"
H=$(grep -n '^# Archived from `mme-code-research.md` (2026-11-15, h290)$' "$ARC" | tail -1 | cut -d: -f1)
[ -n "$H" ] && pass "archive h290 heading at line $H" || fail "archive h290 heading missing"
PAYSTART=$(awk -v h="$H" 'NR>h && /^\*\*11\.29 / {print NR; exit}' "$ARC")
[ -n "$PAYSTART" ] && pass "archive payload starts at line $PAYSTART" || fail "archive payload not found"
tail -n +"$PAYSTART" "$ARC" > "$TMP/payload.md"
printf 'appended payload md5=%s lines=%s\n' "$(md5of "$TMP/payload.md")" "$(lines "$TMP/payload.md")"
[ "$(md5of "$TMP/payload.md")" = "$(md5of "$TMP/block.md")" ] && pass "archive payload is byte-identical to the moved block" || fail "archive payload differs from the block"
head -n "$((PSTART - 1))" "$REC" > "$TMP/re_prefix.md"
tail -n +"$((PEND + 1))" "$REC" > "$TMP/re_suffix.md"
cat "$TMP/re_prefix.md" "$TMP/payload.md" "$TMP/re_suffix.md" > "$TMP/reconstructed.md"
printf 'reconstructed md5=%s lines=%s\n' "$(md5of "$TMP/reconstructed.md")" "$(lines "$TMP/reconstructed.md")"
cmp -s "$TMP/reconstructed.md" "$TMP/old_rec.md" \
  && pass "new record with pointer block replaced by payload is BYTE-IDENTICAL to the old record" \
  || fail "reconstruction is not byte-identical to the old record"
echo

echo "-- retained ranges --"
PREFIX_LEN=$((BLOCK_START - 1))
head -n "$PREFIX_LEN" "$TMP/old_rec.md" > "$TMP/old_prefix.md"
head -n "$PREFIX_LEN" "$REC" > "$TMP/new_prefix.md"
cmp -s "$TMP/old_prefix.md" "$TMP/new_prefix.md" && pass "record lines 1-$PREFIX_LEN byte-identical (banner + §§1-10 + session state + §11.25-28 pointer)" || fail "record prefix changed"
head -n 754 "$TMP/old_rec.md" | md5sum | cut -d' ' -f1 > "$TMP/old754.md5"
head -n 754 "$REC" | md5sum | cut -d' ' -f1 > "$TMP/new754.md5"
printf 'retained 1-754   old=%s new=%s\n' "$(cat "$TMP/old754.md5")" "$(cat "$TMP/new754.md5")"
cmp -s "$TMP/old754.md5" "$TMP/new754.md5" && pass "record lines 1-754 byte-identical" || fail "record lines 1-754 changed"
tail -n +"$((BLOCK_END + 1))" "$TMP/old_rec.md" > "$TMP/old_tail.md"
tail -n +"$((PEND + 1))" "$REC" > "$TMP/new_tail.md"
printf 'retained tail (old %s-end) old=%s new=%s\n' "$((BLOCK_END + 1))" "$(md5of "$TMP/old_tail.md")" "$(md5of "$TMP/new_tail.md")"
cmp -s "$TMP/old_tail.md" "$TMP/new_tail.md" && pass "record tail from line $((BLOCK_END + 1)) byte-identical (§11.53-56 pointer + §11.57-§11.81)" || fail "record tail changed"
OLD57=$(grep -n '^\*\*11\.57 ' "$TMP/old_rec.md" | cut -d: -f1)
NEW57=$(grep -n '^\*\*11\.57 ' "$REC" | cut -d: -f1)
tail -n +"$OLD57" "$TMP/old_rec.md" > "$TMP/old57.md"
tail -n +"$NEW57" "$REC" > "$TMP/new57.md"
printf '§11.57-§11.81   old line %s md5=%s | new line %s md5=%s\n' "$OLD57" "$(md5of "$TMP/old57.md")" "$NEW57" "$(md5of "$TMP/new57.md")"
cmp -s "$TMP/old57.md" "$TMP/new57.md" && pass "§11.57-§11.81 byte-identical" || fail "§11.57-§11.81 changed"
echo

echo "-- archive append --"
head -n "$OLD_ARC_LINES" "$ARC" > "$TMP/arc_prefix.md"
printf 'existing prefix  md5=%s lines=%s bytes=%s cr=%s\n' "$(md5of "$TMP/arc_prefix.md")" "$(lines "$TMP/arc_prefix.md")" "$(bytes "$TMP/arc_prefix.md")" "$(crs "$TMP/arc_prefix.md")"
[ "$(lines "$TMP/arc_prefix.md")" = "$OLD_ARC_LINES" ] && pass "archive keeps its $OLD_ARC_LINES lines" || fail "archive prefix line count changed"
[ "$(bytes "$TMP/arc_prefix.md")" = "$OLD_ARC_WT_BYTES" ] && pass "archive prefix byte size unchanged ($OLD_ARC_WT_BYTES)" || fail "archive prefix size changed"
[ "$(crs "$TMP/arc_prefix.md")" = "$OLD_ARC_WT_CR" ] && pass "archive prefix CR bytes unchanged ($OLD_ARC_WT_CR)" || fail "archive prefix CR bytes changed"
sed '1s/2026-11-04 \.\. 2026-11-08/2026-11-04 .. 2026-11-13/' "$TMP/old_arc_blob.md" > "$TMP/old_arc_edited.md"
head -n "$OLD_ARC_LINES" "$ARC" | tr -d '\r' > "$TMP/arc_prefix_canon.md"
cmp -s "$TMP/old_arc_edited.md" "$TMP/arc_prefix_canon.md" && pass "archive prefix is the old blob with only the named title date edit" || fail "archive prefix differs beyond the title edit"
head -n 1 "$ARC" | tr -d '\r' | grep -qx '# MME research — archive (2026-11-04 .. 2026-11-13)' && pass "archive title date range is 2026-11-04 .. 2026-11-13" || fail "archive title date range"
[ "$((PAYSTART - 1 - OLD_ARC_LINES))" = "$APPEND_LINES" ] && pass "separator + heading occupy $APPEND_LINES lines" || fail "append prefix is $((PAYSTART - 1 - OLD_ARC_LINES)) lines, expected $APPEND_LINES"
sed -n "$((OLD_ARC_LINES + 1)),$((PAYSTART - 1))p" "$ARC" | grep -q '^# Archived from `mme-code-research.md` (2026-11-15, h290)$' \
  && pass "dated h290 archive heading present" || fail "dated h290 archive heading missing"
sed -n "$((OLD_ARC_LINES + 1)),$((PAYSTART - 1))p" "$ARC" | grep -q '^## §11.29-§11.52 ' \
  && pass "§11.29-§11.52 archive heading present" || fail "§11.29-§11.52 archive heading missing"
echo

echo "-- arithmetic --"
REC_ARITH=$((OLD_REC_LINES - BLOCK_LINES + POINTER_LINES))
ARC_ARITH=$((OLD_ARC_LINES + APPEND_LINES + BLOCK_LINES))
printf 'record:  %s - %s + %s = %s (actual %s)\n' "$OLD_REC_LINES" "$BLOCK_LINES" "$POINTER_LINES" "$REC_ARITH" "$(lines "$REC")"
printf 'archive: %s + %s + %s = %s (actual %s)\n' "$OLD_ARC_LINES" "$APPEND_LINES" "$BLOCK_LINES" "$ARC_ARITH" "$(lines "$ARC")"
[ "$REC_ARITH" = "$(lines "$REC")" ] && pass "record arithmetic closes" || fail "record arithmetic does not close"
[ "$ARC_ARITH" = "$(lines "$ARC")" ] && pass "archive arithmetic closes" || fail "archive arithmetic does not close"
echo

echo "-- reference sweep --"
# definitions: bold labels, numbered headings, pointer lines (ranges expanded)
{
  grep -hE '^\*\*11\.' "$REC" "$ARC" | sed -E 's/^\*\*//' | cut -d' ' -f1
  grep -hE '^#+ ' "$REC" "$ARC" | sed 's/§//g' | grep -E '^#+ +11\.[0-9]' | sed -E 's/^#+ +//' | cut -d' ' -f1
  grep -h '^> \*\*§11\.' "$REC" "$ARC" | sed 's/§//g' | sed -E 's/^> \*\*//' | cut -d' ' -f1
} | awk -F'-' 'NF==2 { split($1,a,"."); split($2,b,"."); if (a[1]=="11" && b[1]=="11") for (i=a[2]; i<=b[2]; i++) print "11." i } { print }' \
  | sort -u > "$TMP/defs.txt"
# refs: rewrite §11. to an unambiguous marker, then match; ranges use '-' or en dash
extract_refs() {
  sed 's/§11\./QQ/g; s/§//g; s/–/-/g' "$1" | grep -nEo 'QQ[0-9]+[a-z]?(-QQ[0-9]+[a-z]?)?' \
    | awk -v tag="$2" -F: '{print tag "\t" $1 "\t" $2}'
}
extract_refs "$REC" REC > "$TMP/refs.txt"
extract_refs "$ARC" ARC >> "$TMP/refs.txt"
awk -F'\t' -v ps="$PSTART" -v pe="$PEND" -v pay="$PAYSTART" '
  FNR==NR { def[$1]=1; next }
  {
    tag=$1; ln=$2+0; ref=$3
    n=split(ref, part, "-")
    for (k=1; k<=n; k++) {
      e=part[k]; sub(/^QQ/, "11.", e)
      p=e; sub(/[a-z]$/, "", p)
      num=e; sub(/\..*/, "", num)              # unused
      split(e, q, "."); sec=q[2]+0
      if (!(e in def) && !(p in def)) {
        if (tag=="REC" && ln>=ps && ln<=pe) cls="moved-pointer"
        else if (tag=="ARC" && ln>=pay) cls="moved-block"
        else if (sec>=29 && sec<=52) cls="moved-pointer"
        else cls="retained"
        printf "DANGLING %s:%d §11.%s\n", tag, ln, e
        dang++
      } else if (tag=="REC" && ln>=ps && ln<=pe) cls="moved-pointer"
      else if (tag=="REC") cls=(sec>=29 && sec<=52) ? "moved-pointer" : "retained"
      else if (tag=="ARC" && ln>=pay) cls="moved-block"
      else cls=(sec>=29 && sec<=52) ? "moved-block" : "retained"
      if (tag=="REC") rec[cls]++; else arc[cls]++
    }
  }
  END {
    printf "record : retained=%d moved-pointer=%d moved-block=%d\n", rec["retained"]+0, rec["moved-pointer"]+0, rec["moved-block"]+0
    printf "archive: retained=%d moved-pointer=%d moved-block=%d\n", arc["retained"]+0, arc["moved-pointer"]+0, arc["moved-block"]+0
    printf "dangling=%d\n", dang+0
    exit (dang+0>0)
  }' "$TMP/defs.txt" "$TMP/refs.txt" || fail "reference sweep found dangling §11.N targets"
echo "external files referencing moved §11.29-§11.52 (not edited; they resolve by section number through the pointer lines):"
for f in "$PROG" "$GAUDI"/plans/*.md; do
  [ -f "$f" ] || continue
  [ "$f" = "$REC" ] && continue
  [ "$f" = "$ARC" ] && continue
  c=$(grep -oE '§11\.[0-9]+[a-z]?' "$f" | sed 's/§11\.//' | awk '$1>=29 && $1<=52 {c++} END{print c+0}')
  [ "$c" -gt 0 ] && printf '  %-58s %s\n' "${f#"$GAUDI"/}" "$c"
done
echo

echo "== FAILS: $FAILS =="
[ "$FAILS" -eq 0 ]
