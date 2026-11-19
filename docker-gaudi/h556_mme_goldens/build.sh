#!/bin/sh
# Build h556's MME golden-descriptor harness against the *shipped* SynapseAI generator.
#
# Everything is host-side: libSynapseMme.so is the file the card actually runs, and it
# is linked, not rebuilt.  No card, no thunk, no firmware.
#
#   ./build.sh            # inside the builder container, with /src = Intel_Gaudi3_Software
#                         #             and /libs = gaudi-synapse-libs
set -eu

ROOT=${ROOT:-/src}
LIBS=${LIBS:-/libs}
OUT=${OUT:-/out}
mkdir -p "$OUT"

g++ -std=c++17 -O1 -g \
    -I"$ROOT/mme" \
    -I"$ROOT/mme/include" \
    -I"$ROOT/mme/src" \
    -I"$ROOT/specs" \
    -I"$ROOT/specs_external" \
    -I"$ROOT/specs_h9" \
    -I"$ROOT/3rd-parties" \
    -I"$ROOT/3rd-parties/llvm" \
    -I"$ROOT/3rd-parties/spdlog-1.10.0/include" \
    -I"$ROOT/3rd-parties/magic_enum-0.8.1/include" \
    -I"$ROOT/swtools_sdk/hl_logger/include" \
    -I"$ROOT/swtools_sdk/hl_gcfg/include" \
    -include cstdint \
    -include "$ROOT/mme/include/general_utils.h" \
    -Wno-error -Wno-c++20-compat \
    "$(dirname "$0")/goldens.cpp" \
    -L"$LIBS" -lSynapseMme -lhl_logger -lhl_gcfg \
    -Wl,-rpath,"$LIBS" \
    -o "$OUT/goldens"

echo "built $OUT/goldens"
