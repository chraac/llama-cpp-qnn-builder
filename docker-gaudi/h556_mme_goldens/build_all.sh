#!/bin/sh
# Build the whole SynapseAI MME descriptor-generation stack from the Intel source tree,
# then the h556 harness on top of it.  Host-side only: no card, no thunk, no firmware.
#
# Why from source rather than against /usr/lib/habanalabs/libSynapseMme.so:
# the shipped 1.24.2 library carries per-chip `Gaudi2::MmeBrain` classes while this
# tree carries the unified `MmeCommon::MmeBrain` -- different generations, so the
# shipped .so cannot be driven by these headers.  Building the tree gives us a
# self-consistent generator, which is what we want to read anyway.
#
#   ROOT=/src OUT=/b ./build_all.sh
set -eu

ROOT=${ROOT:-/src}
OUT=${OUT:-/b}
JOBS=${JOBS:-8}

SPDLOG="$ROOT/3rd-parties/spdlog-1.10.0/include"
FLAGS="-I$ROOT/3rd-parties -I$SPDLOG -include cstdint"

# a c++ wrapper that always wins the last word on warnings
cat > /tmp/cxx <<'EOF'
#!/bin/sh
exec /usr/bin/c++ "$@" -Wno-error=c++20-compat -Wno-c++20-compat -Wno-error
EOF
chmod +x /tmp/cxx

mkdir -p "$OUT/hll" "$OUT/gcfg" "$OUT/mme" "$OUT/libs" "$OUT/bin"

echo "== hl_logger =="
cmake -S "$ROOT/swtools_sdk/hl_logger" -B "$OUT/hll" \
      -DCMAKE_BUILD_TYPE=Release -DTESTS_ENABLED=OFF \
      -DCMAKE_CXX_COMPILER=/tmp/cxx \
      -DCMAKE_CXX_FLAGS="$FLAGS" >"$OUT/hll.cfg.log" 2>&1 || { tail -20 "$OUT/hll.cfg.log"; exit 1; }
cmake --build "$OUT/hll" -j"$JOBS" >"$OUT/hll.build.log" 2>&1 || { tail -20 "$OUT/hll.build.log"; exit 1; }

echo "== hl_gcfg =="
export SWTOOLS_SDK_ROOT="$ROOT/swtools_sdk"
export HL_LOGGER_INCLUDE_DIRS="$ROOT/swtools_sdk/hl_logger/include"
export HL_GCFG_INCLUDE_DIRS="$ROOT/swtools_sdk/hl_gcfg/include"
export BUILD_ROOT_LATEST="$OUT/hll/lib"
cmake -S "$ROOT/swtools_sdk/hl_gcfg" -B "$OUT/gcfg" \
      -DCMAKE_BUILD_TYPE=Release -DTESTS_ENABLED=OFF \
      -DCMAKE_CXX_COMPILER=/tmp/cxx \
      -DCMAKE_CXX_FLAGS="$FLAGS -I$ROOT/swtools_sdk/hl_logger/include" \
      -DHL_LOGGER_ROOT="$OUT/hll" >"$OUT/gcfg.cfg.log" 2>&1 || { tail -25 "$OUT/gcfg.cfg.log"; exit 1; }
cmake --build "$OUT/gcfg" -j"$JOBS" >"$OUT/gcfg.build.log" 2>&1 || { tail -20 "$OUT/gcfg.build.log"; exit 1; }

cp "$OUT"/hll/lib/*.so* "$OUT"/gcfg/lib/*.so* "$OUT/libs/" 2>/dev/null || true

echo "== SynapseMme =="
export MME_ROOT="$ROOT/mme"
export SPECS_ROOT="$ROOT/specs"
export SPECS_EXT_ROOT="$ROOT/specs_external"
export SPECS_ROOT_H9="$ROOT/specs_h9"
export HABANA_SOFTWARE_STACK="$ROOT"
export HABANALABS_ROOT="$ROOT/habanalabs"
export SPDLOG_ROOT="$SPDLOG"
export CORAL_SIM_ROOT="$ROOT/coral-sim"
export BUILD_ROOT_LATEST="$OUT/libs"
export HL_LOGGER_INCLUDE_DIRS="$ROOT/swtools_sdk/hl_logger/include"
export HL_GCFG_INCLUDE_DIRS="$ROOT/swtools_sdk/hl_gcfg/include"
export SWTOOLS_SDK_ROOT="$ROOT/swtools_sdk"

cmake -S "$ROOT/mme" -B "$OUT/mme" \
      -DCMAKE_BUILD_TYPE=Release -DMME_VER=OFF -DTESTS_ENABLED=OFF \
      -DSYN_DEPEND=OFF -DSIM_DEPEND=OFF -DGAUDI_EN=OFF -DGAUDI3_EN=OFF \
      -DSWTOOLS_DEP=ON \
      -DCMAKE_CXX_COMPILER=/tmp/cxx \
      -DCMAKE_CXX_FLAGS="-I$ROOT/mme -include cstdint -include $ROOT/mme/include/general_utils.h" \
      >"$OUT/mme.cfg.log" 2>&1 || { tail -25 "$OUT/mme.cfg.log"; exit 1; }
cmake --build "$OUT/mme" -j"$JOBS" >"$OUT/mme.build.log" 2>&1 || { tail -25 "$OUT/mme.build.log"; exit 1; }

cp "$OUT"/mme/lib/*.so* "$OUT/libs/" 2>/dev/null || true

echo "== h556 goldens =="
ROOT="$ROOT" LIBS="$OUT/libs" OUT="$OUT/bin" \
     "$(dirname "$0")/build.sh" \
     >"$OUT/goldens.build.log" 2>&1 || { tail -30 "$OUT/goldens.build.log"; exit 1; }

echo "== done: $OUT/bin/goldens =="
