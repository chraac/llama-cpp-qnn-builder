#!/bin/bash
# h1188 diag2 (ZERO 27B loads): isolate the llama-bench arg llama-bench rejects.
set -u
[ -d /mnt/build_gaudi ] || exit 1
cd /mnt/build_gaudi || exit 1
X=/nonexistent.gguf
try() {  # try <label> <args...>
    local lbl="$1"; shift
    echo "===== $lbl: $* ====="
    ./llama-bench -m "$X" "$@" </dev/null 2>&1 | grep -aiE "error|invalid|unknown|unrecognized|usage|missing arg|-kvo|-nkvo|kv-offload" | head -6
    echo "  rc=${PIPESTATUS[0]}"
}
try exact     -p 32,128,512 -n 16 -r 5 -ngl 99 -kvo -lm dio -v
try no_kvo    -p 32,128,512 -n 16 -r 5 -ngl 99           -lm dio -v
try no_lm     -p 32,128,512 -n 16 -r 5 -ngl 99 -kvo            -v
try no_v      -p 32,128,512 -n 16 -r 5 -ngl 99 -kvo -lm dio
try nkvo_bare -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo -lm dio -v
exit 0
