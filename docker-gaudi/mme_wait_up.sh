#!/bin/bash
# Wait for the card to come back after a leaked-CS reset (~40 s firmware reload)
# and report whether it is answering. Run as: ./mme_wait_up.sh [tries]
cd /mnt/build_gaudi || exit 1
tries="${1:-8}"
for i in $(seq 1 "$tries"); do
    echo "--- attempt $i ---"
    if ./gaudi-bringup smoke 2>&1 | tail -3; then
        if ./gaudi-bringup smoke 2>&1 | grep -q "PASS"; then
            echo "=== card up after $i attempt(s) ==="
            exit 0
        fi
    fi
    sleep 10
done
echo "=== card still down after $tries attempts ==="
exit 1
