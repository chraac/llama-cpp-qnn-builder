#!/bin/bash
# h135 probe arm - the n=8/32/512 q4_0 MUL_MAT ladder on the seven delta-layer
# shapes, through test-backend-ops' --test-file generic-op format (perf mode's
# built-in case list has no n=32 and no m=17408/k=5120 case).
set -u
case "${1:-}" in
  smoke)
    exec ./gaudi-bringup smoke
    ;;
  ladder)
    exec ./test-backend-ops perf -o MUL_MAT -b GAUDI0 --test-file h135_mulmat_ladder.cases
    ;;
  *)
    echo "usage: h135_probe.sh smoke|ladder"
    exit 1
    ;;
esac
