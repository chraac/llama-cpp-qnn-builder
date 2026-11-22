#!/bin/bash
# h726 — the device f16->f32 cast: byte-exactness AND price, on both MME axes.
# The node rung is model-free; correctness is the exit gate now (h726).
set -u
echo "===== N axis: n_tok=512 n=17408 k=5120 ====="
./gaudi-bringup mme_node_cost
echo "N_AXIS_RC=$?"
echo "===== K axis: n_tok=512 n=5120 k=17408 ====="
GAUDI_NODE_N=5120 GAUDI_NODE_K=17408 ./gaudi-bringup mme_node_cost
echo "K_AXIS_RC=$?"
