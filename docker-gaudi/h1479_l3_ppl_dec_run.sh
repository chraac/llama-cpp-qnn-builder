#!/bin/bash
# run decode perplexity pair on card (lock held for the pair)
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1479_l3_prof
TAG=h1479l3; REV=3455f8f9a2
OUT=run_logs/gaudi/device/h1479l3
LOG=$OUT/launch_ppldec.log
cp docker-gaudi/h1479_l3_ppl.sh "$TREE/"
ssh -o BatchMode=yes "$HOST" 'mkdir /tmp/gaudi_card.lock 2>/dev/null' || { echo "lock busy" | tee -a "$LOG"; exit 3; }
trap 'ssh -o BatchMode=yes '"$HOST"' "rmdir /tmp/gaudi_card.lock 2>/dev/null"' EXIT
for m in off on; do
  r0=$(ssh -o BatchMode=yes "$HOST" "journalctl -k | grep -c 'Successfully finished resetting'" 2>/dev/null | tr -d '\r')
  echo "[$(date -u +%FT%TZ)] start ppldec_$m resets=$r0" >> "$LOG"
  bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- env PPL_CHUNKS=2 PPL_BS=1 bash ./h1479_l3_ppl.sh "$m" "$TAG" "ppldec_${m}" > "$OUT/arms/ppldec_${m}.console.log" 2>&1 || true
  r1=$(ssh -o BatchMode=yes "$HOST" "journalctl -k | grep -c 'Successfully finished resetting'" 2>/dev/null | tr -d '\r')
  D=$OUT/h1479l3_ppldec_${m}.${REV}.log
  echo "[$(date -u +%FT%TZ)] end ppldec_$m resets=$r0->$r1 gate=$(grep -a '^  gate:' "$D" | tail -1)" >> "$LOG"
done
echo "ALL PPLDEC DONE" >> "$LOG"
