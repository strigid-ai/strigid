#!/usr/bin/env bash
set -euo pipefail

VAL_DIR=/var/tmp/strigid-v080-validation
MODEL_DIR=/models/nemochonk-nano-95b-a7b
MODEL_GGUF=/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf
MMPROJ_GGUF=/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
IMG_V072=localhost/strigid:v0.7.2
IMG_V080=${IMG_V080:-localhost/strigid:v0.8.0-rc1}
PORT=18735

avail_mib() {
  awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo
}

assert_mem_floor() {
  local avail
  avail=$(avail_mib)
  if [ "$avail" -lt 6144 ]; then
    echo "ERROR: MemAvailable (${avail} MiB) is below 6 GiB safety floor!" >&2
    exit 1
  fi
}

wait_cool_silicon() {
  for _ in $(seq 1 20); do
    local edge_int
    edge_int=$(sensors 2>/dev/null | awk '/edge:/{gsub(/[^0-9.]/,"",$2); print int($2); exit}' || echo 25)
    if [ "${edge_int:-25}" -le 35 ]; then
      break
    fi
    sleep 2
  done
}

cleanup() {
  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
  sleep 2
  sudo systemctl start strigid.service
  for _ in $(seq 1 150); do
    if curl -fsS http://127.0.0.1:8080/ready >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  sudo systemctl start strigid-image.service >/dev/null 2>&1 || true
  sudo systemctl start llm-watchdog.timer >/dev/null 2>&1 || true
  curl -fsS http://127.0.0.1:8080/ready && echo " (live strigid.service READY on :8080)"
}
trap cleanup EXIT

sudo systemctl stop llm-watchdog.timer llm-watchdog.service strigid-image.service strigid.service >/dev/null 2>&1 || true
sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
sleep 3
assert_mem_floor

run_fb_phase() {
  local phase_id="$1"
  local ver="$2"
  local img="$3"
  local rnd="$4"

  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
  sleep 3
  wait_cool_silicon
  assert_mem_floor

  sudo podman run -d --name strigid-abba-bench \
    --network=host --ipc=host \
    --user 999:983 --group-add 991 --group-add 44 \
    --device /dev/kfd --device /dev/dri \
    --cap-drop=ALL --ulimit memlock=-1:-1 \
    -v "$MODEL_DIR:/models:ro" \
    -e HOME=/tmp \
    -e STRIGID_ACCEPT_ANY_MODEL=1 \
    -e STRIGID_THINKING_ANSWER_ROOM=1024 \
    -e STRIGID_NEMOCHONK_MEDIUM_EFFORT=low \
    -e STRIGID_NEMOCHONK_DEFAULT_EFFORT=low \
    -e STRIGID_NGRAM_PATH=/models/nemochonk.sngram \
    "$img" \
    serve --host 127.0.0.1 --port "$PORT" --sessions 8 --max-request-bytes 33554432 \
    llm --model "$MODEL_GGUF" \
        --mmproj "$MMPROJ_GGUF" \
        --served-model-name nemochonk-nano-95b-a7b \
        --served-model-name qwen3.8-flash-next \
        --accept-any-model \
        --context 262144 --max-tokens 32768 \
        --reasoning-budget 2048 --thinking-answer-room 1024 \
        --cache-ram-bytes 17179869184 --speculative mtp >/dev/null

  for _ in $(seq 1 150); do
    if curl -fsS "http://127.0.0.1:${PORT}/ready" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  sleep 3

  python3 "$VAL_DIR/abba_fullbudget_sweeps.py" \
    --port "$PORT" \
    --phase-id "$phase_id" \
    --version "$ver" \
    --round "$rnd" \
    --out "$VAL_DIR/raw"

  if [ "$phase_id" = "B2" ]; then
    python3 "$VAL_DIR/vit_bench_v080.py" "$PORT" "$VAL_DIR/raw/v080_vit_val.json"
  fi

  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
}

run_fb_phase "A1" "v0.7.2" "$IMG_V072" 1
run_fb_phase "B1" "v0.8.0" "$IMG_V080" 1
run_fb_phase "B2" "v0.8.0" "$IMG_V080" 2
run_fb_phase "A2" "v0.7.2" "$IMG_V072" 2

python3 "$VAL_DIR/abba_fullbudget_sweeps.py" --analyze "$VAL_DIR/raw"
sudo podman tag "$IMG_V080" localhost/strigid:v0.8.0
