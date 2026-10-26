#!/bin/bash
cd /llama_cpp_build || exit 1
export GGML_GAUDI_FAKE=/llama_cpp_build/bin/libggml-gaudi-stub.so
./bin/gaudi-bringup fw_bringup > /tmp/fwb.log 2>&1
echo "exit=$?"
tail -4 /tmp/fwb.log
