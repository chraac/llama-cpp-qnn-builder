#!/bin/sh
# h576 pre-check: does the pulled MME closure, compiled WITHOUT SWTOOLS_DEP
# (the vendor tree's own logging-free configuration), reproduce the 24 h556
# goldens byte-for-byte?  Runs host-side in the builder container.
#
#   ROOT=/src OUT=/b/precheck_nosw ./h576_precheck_nosw.sh
set -eu

ROOT=${ROOT:-/src}
OUT=${OUT:-/b/precheck_nosw}
JOBS=${JOBS:-8}

LIST="
gaudi/gaudi_geo_attr
gaudi/gaudi_linear_ranges
gaudi/gaudi_mme_hal_reader
gaudi/mme_agu_stat
gaudi/mme_descriptor_generator_conv
gaudi/new_descriptor_generator/agu_config_bgemm
gaudi/new_descriptor_generator/agu_config_conv
gaudi/new_descriptor_generator/dedw_unroll
gaudi/new_descriptor_generator/mme_descriptor_generator
gaudi/new_descriptor_generator/mme_descriptor_generator_common
gaudi2/agu_iterator
gaudi2/gaudi2_agu_config
gaudi2/gaudi2_geo_attr
gaudi2/gaudi2_linear_ranges
gaudi2/gaudi2_mme_hal_reader
gaudi2/gaudi2_mme_signal_info
gaudi2/gaudi2_sbreuse
gaudi2/gaudi2_utils
gaudi2/mme_agu_simulator
gaudi2/mme_descriptor_generator
gaudi3/gaudi3_agu_config
gaudi3/gaudi3_geo_attr
gaudi3/gaudi3_mme_hal_reader
gaudi3/gaudi3_mme_signal_info
gaudi3/gaudi3_sbreuse
gaudi3/mme_descriptor_generator
mme_common/access_pattern_factory
mme_common/access_pattern_parallelism
mme_common/aspect_factory
mme_common/common_agu_config
mme_common/common_geo_attr
mme_common/common_linear_ranges
mme_common/common_sbreuse
mme_common/conv_sub_problems
mme_common/descriptor_cache
mme_common/memory_config
mme_common/mme_assert
mme_common/mme_brain
mme_common/mme_common_utils
mme_common/mme_descriptor_generator_base
mme_common/mme_params_dumper
mme_common/mme_signal_info
mme_common/multipliers_generator
mme_common/operand_access
mme_common/print_utils
mme_common/recipe
mme_common/recipe_generator
mme_common/recurring_misalignment_opt
mme_common/spatial_dims_mapping
utils/descriptor_dumper
utils/gaudi2_desc_dumper
utils/gaudi3_desc_dumper
utils/gaudi_desc_dumper
utils/iterators
utils/logger
"

INC="-I$ROOT/mme -I$ROOT/mme/src -I$ROOT/mme/include -I$ROOT/mme/src/mme_common \
-I$ROOT/specs -I$ROOT/specs_external -I$ROOT/specs_h9 -I$ROOT/3rd-parties \
-I$ROOT/3rd-parties/llvm -I$ROOT/3rd-parties/spdlog-1.10.0/include \
-I$ROOT/habanalabs/include/uapi"
FLAGS="-std=gnu++17 -O1 -fPIC -Wno-error -Wno-c++20-compat $INC \
-include cstdint -include $ROOT/mme/include/general_utils.h"

mkdir -p "$OUT/obj" "$OUT/regen"

export ROOT OUT FLAGS

echo "== compile $(echo $LIST | wc -w) TUs (no SWTOOLS_DEP) =="
printf '%s\n' $LIST | xargs -P "$JOBS" -I{} sh -c '
    f="$1"
    o="$OUT/obj/$(echo "$f" | tr / _).o"
    /usr/bin/c++ $FLAGS -c "$ROOT/mme/src/$f.cpp" -o "$o"
' _ {}
ar qc "$OUT/libmme_nosw.a" "$OUT"/obj/*.o

echo "== link the h556 harness =="
/usr/bin/c++ $FLAGS /harness/goldens.cpp "$OUT/libmme_nosw.a" -lpthread -ldl \
    -o "$OUT/goldens_nosw"
ldd "$OUT/goldens_nosw" | grep -i synapse && { echo "SYNAPSE DEP FOUND"; exit 1; } || true
echo "nm -D synapse count: $(nm -D "$OUT/goldens_nosw" 2>/dev/null | grep -ci synapse || true)"

echo "== regen 24 =="
G="$OUT/goldens_nosw"
run() { name=$1; m=$2; n=$3; k=$4; e=$5; $G --m $m --n $n --k $k --op ab --in fp16 --out fp16 --geo auto --words --engine $e > "$OUT/regen/$name"; }
for e in 0 1; do
    run desc_27b_q_e$e.txt    512 5120 5120 $e
    run desc_27b_kv_e$e.txt   512 6144 5120 $e
    run desc_27b_gate_e$e.txt 512 13824 5120 $e
    run desc_27b_qkv_e$e.txt  512 17408 5120 $e
    run desc_27b_ffn_e$e.txt  512 27648 5120 $e
    run desc_27b_down_e$e.txt 512 5120 17408 $e
    run desc_m1024n1024k2048_e$e.txt 1024 1024 2048 $e
    run desc_m512n512k2048_e$e.txt 512 512 2048 $e
    run desc_m512n512k256_e$e.txt  512 512 256 $e
    run desc_m512n4096k4096_e$e.txt 512 4096 4096 $e
    run desc_m512n32k256_e$e.txt   512 32 256 $e
done
$G --m 32 --n 32 --k 64   --op ab --in fp16 --out fp16 --geo auto --words --engine 0 > "$OUT/regen/desc_m32n32k64.txt"
$G --m 32 --n 32 --k 2048 --op ab --in fp16 --out fp16 --geo auto --words --engine 0 > "$OUT/regen/desc_m32n32k2048.txt"

echo "== diff against /harness/out =="
bad=0
for g in /harness/out/desc_*.txt; do
    b=$(basename "$g")
    case "$b" in gemm4096*|our_probe*|vendor_*) continue;; esac
    if cmp -s "$g" "$OUT/regen/$b"; then
        echo "OK   $b"
    else
        echo "DIFF $b ($(cmp -l "$g" "$OUT/regen/$b" 2>/dev/null | wc -l) bytes)"
        bad=$((bad+1))
    fi
done
echo "== $bad differing =="
exit $bad
