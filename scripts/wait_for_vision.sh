#!/bin/bash
set -e

for _ in $(seq 1 30); do
    if [ -s /tmp/guide_dog_state.json ]; then
        exit 0
    fi
    sleep 1
done

echo "等待视觉状态超时：/tmp/guide_dog_state.json" >&2
exit 1
