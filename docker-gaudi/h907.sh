#!/bin/bash
# h907: the cells h894 did not reach -- 27B determinism, and the server path.
#   ./h907.sh det     : p1_race 8 runs, 27B, -nkvo 1, both defaults on
#   ./h907.sh server  : one completion through llama-server (attested + non-empty)
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
M27=models/Qwen3.8-27B-q4.gguf
case "${1:-det}" in
det)
  env P1_MODEL="$M27" P1_RUNS=8 P1_TOK=64 P1_RAW="$OUT/h907_det_raw.$REV.log" \
      ./p1_race.sh -c 512 -nkvo > "$OUT/h907_det.$REV.log" 2>&1
  rc=$?
  echo "== h907 det rc=$rc ==" | tee -a "$OUT/h907_det.$REV.summary"
  grep -aE 'PASS|FAIL|hash|identical|determin|hash' "$OUT/h907_det.$REV.log" | tail -14 | tee -a "$OUT/h907_det.$REV.summary"
  ;;
server)
  L="$OUT/h907_server.$REV.log"; : > "$L"
  ./llama-server -m "$M27" -c 512 -ngl 99 -nkvo --port 18080 --host 127.0.0.1 >> "$L" 2>&1 &
  PID=$!
  ok=0; i=0
  for i in $(seq 1 240); do
    if curl -sf -o /dev/null http://127.0.0.1:18080/health; then ok=1; break; fi
    if ! kill -0 $PID 2>/dev/null; then break; fi
    sleep 1
  done
  echo "health=$ok after ${i}s pid_alive=$(kill -0 $PID 2>/dev/null && echo yes || echo no)" | tee -a "$L"
  if [ "$ok" = 1 ]; then
    curl -s http://127.0.0.1:18080/completion \
      -H 'Content-Type: application/json' \
      -d '{"prompt":"The capital of France is","n_predict":16,"temperature":0}' \
      > "$OUT/h907_server_completion.$REV.json" 2>> "$L"
    echo "--- completion (first 600 B) ---" | tee -a "$L"
    head -c 600 "$OUT/h907_server_completion.$REV.json" | tee -a "$L"
    echo "" | tee -a "$L"
    echo "attest: $(grep -ac '\[gaudi-device\] hlthunk launcher: card' "$L")" | tee -a "$L"
  fi
  kill $PID 2>/dev/null; sleep 2; kill -9 $PID 2>/dev/null
  echo "[h907_server] done"
  ;;
esac
