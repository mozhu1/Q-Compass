#!/bin/bash
set -u

GPU_IDS="${GPU_IDS:-3,4}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-5}"
MONITOR_LOG="${MONITOR_LOG:-/home/data1/lq/Q-Compass-code/checkpoints/koniq_qwen3vl4b_batch64/gpu34_monitor.csv}"

mkdir -p "$(dirname "$MONITOR_LOG")"
if [[ ! -s "$MONITOR_LOG" ]]; then
    printf '%s\n' 'timestamp,index,memory_used_mib,memory_total_mib,gpu_util_percent,power_watts,temperature_c' > "$MONITOR_LOG"
fi

while true; do
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    nvidia-smi -i "$GPU_IDS" \
        --query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu \
        --format=csv,noheader,nounits |
        while IFS= read -r sample; do
            printf '%s,%s\n' "$timestamp" "$sample"
        done
    sleep "$INTERVAL_SECONDS"
done | tee -a "$MONITOR_LOG"
