#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=/root/cz/lq/Q-Compass-full
DOWNLOAD_DIR="$ROOT_DIR/datasets/RichHF-18K/_downloads/richhf_18k_with_images"
BASE_URL="https://huggingface.co/datasets/Exploration/richhf_18k_with_images/resolve/main/data"
CHUNK_SIZE=$((32 * 1024 * 1024))

mkdir -p "$DOWNLOAD_DIR"
files=(
  train-00000-of-00006.parquet train-00001-of-00006.parquet
  train-00002-of-00006.parquet train-00003-of-00006.parquet
  train-00004-of-00006.parquet train-00005-of-00006.parquet
  validation-00000-of-00001.parquet test-00000-of-00001.parquet
)

download_one() {
  local file="$1" target="$DOWNLOAD_DIR/$1" expected=""
  local -a proxies=("${IQA_HTTP_PROXY:-http://10.127.48.4:3128}" "http://10.127.48.11:3128")
  case "$file" in
    train-00000-of-00006.parquet) expected=453270137;;
    train-00001-of-00006.parquet) expected=448269773;;
    train-00002-of-00006.parquet) expected=453884385;;
    train-00003-of-00006.parquet) expected=461885950;;
    train-00004-of-00006.parquet) expected=476682797;;
    train-00005-of-00006.parquet) expected=506402185;;
    validation-00000-of-00001.parquet) expected=171580365;;
    test-00000-of-00001.parquet) expected=179388824;;
  esac
  if [[ -f "$target" && "$(stat -c %s "$target")" == "$expected" ]]; then
    echo "[$(date -u +'%F %T')] already complete: $file"; return
  fi
  local chunk_dir="$DOWNLOAD_DIR/.chunks/$file"
  mkdir -p "$chunk_dir"
  echo "[$(date -u +'%F %T')] downloading in ${CHUNK_SIZE} byte chunks: $file"
  local start=0 end expected_chunk part actual proxy ok
  while (( start < expected )); do
    end=$((start + CHUNK_SIZE - 1))
    (( end >= expected )) && end=$((expected - 1))
    expected_chunk=$((end - start + 1))
    part="$chunk_dir/$(printf '%012d' "$start").part"
    if [[ -f "$part" && "$(stat -c %s "$part")" == "$expected_chunk" ]]; then
      start=$((end + 1)); continue
    fi
    ok=0
    for proxy in "${proxies[@]}"; do
      for attempt in 1 2 3 4; do
        echo "[$(date -u +'%F %T')] $file bytes $start-$end via $proxy (attempt $attempt)"
        if curl --fail --location --proxy "$proxy" --connect-timeout 60 --max-time 300 \
          --retry 1 --retry-delay 3 --retry-all-errors --range "$start-$end" \
          --header "Authorization: Bearer ${HF_TOKEN:-}" \
          --output "$part.partial" "$BASE_URL/$file?download=true"; then
          actual="$(stat -c %s "$part.partial")"
          if [[ "$actual" == "$expected_chunk" ]]; then
            mv "$part.partial" "$part"; ok=1; break 2
          fi
          echo "chunk size mismatch: $actual != $expected_chunk" >&2
        fi
        sleep 2
      done
    done
    (( ok == 1 )) || { echo "failed chunk $file $start-$end" >&2; return 1; }
    start=$((end + 1))
  done
  local assembled="$target.assembled"
  : > "$assembled"
  for ((start=0; start<expected; start+=CHUNK_SIZE)); do
    part="$chunk_dir/$(printf '%012d' "$start").part"
    cat "$part" >> "$assembled"
  done
  actual="$(stat -c %s "$assembled")"
  [[ "$actual" == "$expected" ]] || { echo "assembled size mismatch: $file $actual != $expected" >&2; return 1; }
  mv "$assembled" "$target"
  echo "[$(date -u +'%F %T')] complete: $file ($actual bytes)"
}
export DOWNLOAD_DIR BASE_URL CHUNK_SIZE
export -f download_one
printf '%s\n' "${files[@]}" | xargs -P 4 -n 1 bash -c 'download_one "$1"' _
echo "[$(date -u +'%F %T')] all RichHF image shards downloaded"
