#!/bin/bash
# h1372 -- the ~12.5 us fixed per-pass intercept `a` ladder, model-free.
# Thin wrapper over h1371_probe.sh: selects the h1372 arm table and the
# phase4m_pass_fixed log root (H_OUT/H_TREE/H_ITERS/H_WARMUP/H_TIMEOUT pass
# through from the environment).  Run inside the device container:
#   ./h1372_probe.sh [arm ...]
set -u
_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export H_PHASE=h1372
exec bash "$_script_dir/h1371_probe.sh" "$@"
