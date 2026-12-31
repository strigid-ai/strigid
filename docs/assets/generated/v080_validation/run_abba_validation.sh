#!/usr/bin/env bash
set -euo pipefail

VAL_DIR=/var/tmp/strigid-v080-validation
MODEL_DIR=/models/nemochonk-nano-95b-a7b
MODEL_GGUF=/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf
MMPROJ_GGUF=/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
IMG_V072=localhost/strigid:v0.7.2
IMG_V080=${IMG_V080:-localhost/strigid:v0.8.0-rc1}
PORT=18735
MODE=${1:-all}  # "parity", "abba", or "all"

mkdir -p "$VAL_DIR/raw"

gtt_used_mib() {
  local sum=0
  for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    if [ -r "$f" ]; then
      local b
      b=$(cat "$f")
      sum=$((sum + b / 1048576))
    fi
  done
  echo "$sum"
}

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

thermal_snapshot() {
  sensors 2>/dev/null | awk '
    /edge:/ {edge=$2}
    /Tctl:/ {tctl=$2}
    /PPT:/  {ppt=$2" "$3}
    END {printf "edge=%s tctl=%s ppt=%s", (edge?edge:"n/a"), (tctl?tctl:"n/a"), (ppt?ppt:"n/a")}
  '
}

wait_cool_silicon() {
  for _ in $(seq 1 23); do
    local edge_int
    edge_int=$(sensors 2>/dev/null | awk '/edge:/{gsub(/[^0-9.]/,"",$2); print int($2); exit}' || echo 25)
    if [ "${edge_int:-25}" -le 35 ]; then
      break
    fi
    sleep 2
  done
}

cleanup() {
  echo "=== [CLEANUP] Removing validation containers and restoring live strigid.service ==="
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
  systemctl is-active strigid.service llm-watchdog.timer
}
trap cleanup EXIT

echo "=== [0] Recording host, image, and model weight provenance ==="
{
  date -u +"started_utc=%Y-%m-%dT%H:%M:%SZ"
  uname -a
  sudo podman inspect "$IMG_V072" --format "v0.7.2_image={{.Id}} digest={{.Digest}} created={{.Created}}"
  sudo podman inspect "$IMG_V080" --format "v0.8.0_image={{.Id}} digest={{.Digest}} created={{.Created}}"
  printf "v0.7.2_nix_store_path=" && sudo podman run --rm --entrypoint /bin/sh "$IMG_V072" -c "readlink -f /usr/local/bin/strigid"
  printf "v0.8.0_nix_store_path=" && sudo podman run --rm --entrypoint /bin/sh "$IMG_V080" -c "readlink -f /usr/local/bin/strigid"
  ls -lh --time-style=long-iso "$MODEL_DIR"
} | tee "$VAL_DIR/raw/host_and_provenance.txt"

echo "=== Stopping live services for isolated loopback validation ==="
sudo systemctl stop llm-watchdog.timer llm-watchdog.service >/dev/null 2>&1 || true
sudo systemctl stop strigid-image.service >/dev/null 2>&1 || true
sudo systemctl stop strigid.service >/dev/null 2>&1 || true
sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
sleep 3
assert_mem_floor

run_gpu_v080() {
  local bin="$1"
  shift
  sudo podman run --rm --ipc=host --user 0 \
    --device /dev/kfd --device /dev/dri \
    -v "$MODEL_DIR:/models:ro" \
    -v "$VAL_DIR:/bench:rw" \
    --entrypoint "$bin" \
    "$IMG_V080" "$@"
}

run_parity() {
  echo "=== [ORACLES] Verifying v0.8.0 GPU Parity & Kernel Gates (PackDense12, Bounded FilteredRows, 1..16 Rollback, Spec+BoundedHead, 8/16-Sess Batch) ==="
  assert_mem_floor
  if [ ! -s "$VAL_DIR/oracle_val.ids" ]; then
    run_gpu_v080 /usr/local/bin/strigid-tokenize --model "$MODEL_GGUF" --out /bench/oracle_val.ids /bench/nemochonk_engine_ref.cpp
  fi
  {
    echo "--- strigid-dense-test (PackDense12 12-bit router bit-identity) ---"
    run_gpu_v080 /usr/local/bin/strigid-dense-test
    echo "--- strigid-coupled-test (Gumbel-max, sharpened drafts & GPU 2-bit bounded FilteredRowsMatch) ---"
    run_gpu_v080 /usr/local/bin/strigid-coupled-test
    echo "--- strigid-activations-test ---"
    run_gpu_v080 /usr/local/bin/strigid-activations-test
    echo "--- strigid-recurrence-test ---"
    run_gpu_v080 /usr/local/bin/strigid-recurrence-test
    echo "--- strigid-indexer-test ---"
    run_gpu_v080 /usr/local/bin/strigid-indexer-test
    echo "--- strigid-stream-kernels-test (queues=1 & queues=2) ---"
    sudo podman run --rm --ipc=host --user 0 --device /dev/kfd --device /dev/dri -e GPU_MAX_HW_QUEUES=1 \
      --entrypoint /usr/local/bin/strigid-stream-kernels-test "$IMG_V080" --queues 1
    sudo podman run --rm --ipc=host --user 0 --device /dev/kfd --device /dev/dri -e GPU_MAX_HW_QUEUES=2 \
      --entrypoint /usr/local/bin/strigid-stream-kernels-test "$IMG_V080" --queues 2
    echo "--- strigid-vision-kernels-test ---"
    run_gpu_v080 /usr/local/bin/strigid-vision-kernels-test
    echo "--- strigid-gemv-bench ---"
    run_gpu_v080 /usr/local/bin/strigid-gemv-bench
    echo "--- strigid-rollback-check (1..16 copy rows) ---"
    run_gpu_v080 /usr/local/bin/strigid-rollback-check --model "$MODEL_GGUF" --mtp __embedded__ --ids /bench/oracle_val.ids
    echo "--- strigid-spec-check (includes AR bounded head 262k bound verification) ---"
    run_gpu_v080 /usr/local/bin/strigid-spec-check --model "$MODEL_GGUF" --mtp __embedded__ --ids /bench/oracle_val.ids
    echo "--- strigid-batch-check (--batch 8 & --batch 16) ---"
    run_gpu_v080 /usr/local/bin/strigid-batch-check --model "$MODEL_GGUF" --mtp __embedded__ --ids /bench/oracle_val.ids --batch 8 --gen 6
    run_gpu_v080 /usr/local/bin/strigid-batch-check --model "$MODEL_GGUF" --mtp __embedded__ --ids /bench/oracle_val.ids --batch 16 --gen 6
  } | tee "$VAL_DIR/raw/v080_parity_reconfirm.txt"
}

run_phase() {
  local phase_id="$1"
  local ver="$2"
  local img="$3"
  local rnd="$4"

  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
  sleep 4
  wait_cool_silicon
  assert_mem_floor

  local pre_avail pre_gtt pre_therm
  pre_avail=$(avail_mib)
  pre_gtt=$(gtt_used_mib)
  pre_therm=$(thermal_snapshot)
  echo "=== [PHASE ${phase_id}] ${ver} (${img}) round=${rnd} | pre_boot: MemAvail=${pre_avail}MiB GTT=${pre_gtt}MiB ${pre_therm} ===" \
    | tee "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_boot.txt"

  local t0 t1 boot_s
  t0=$(date +%s.%N)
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
    if ! sudo podman ps --format "{{.Names}}" | grep -qx strigid-abba-bench; then
      echo "ERROR: strigid-abba-bench exited during boot (${phase_id})" >&2
      sudo podman logs strigid-abba-bench >&2 || true
      exit 1
    fi
    sleep 1
  done
  t1=$(date +%s.%N)
  boot_s=$(python3 -c "print(f'{${t1} - ${t0}:.2f}')")
  sleep 4

  local set_avail set_gtt set_therm
  set_avail=$(avail_mib)
  set_gtt=$(gtt_used_mib)
  set_therm=$(thermal_snapshot)
  echo "settled_+4s (boot=${boot_s}s): MemAvail=${set_avail}MiB GTT=${set_gtt}MiB ${set_therm}" \
    | tee -a "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_boot.txt"
  sudo podman logs strigid-abba-bench 2>&1 | grep -E 'event=(queue_budget|side_stream|backing_prepared|load_completed|listening)' \
    | tee -a "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_boot.txt"

  python3 "$VAL_DIR/abba_validate_v080.py" \
    --port "$PORT" \
    --phase-id "$phase_id" \
    --version "$ver" \
    --round "$rnd" \
    --out "$VAL_DIR/raw"

  local end_therm
  end_therm=$(thermal_snapshot)
  echo "post_phase: MemAvail=$(avail_mib)MiB GTT=$(gtt_used_mib)MiB ${end_therm}" \
    | tee -a "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_boot.txt"
  sudo podman logs strigid-abba-bench > "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_server.log" 2>&1
  grep -E 'event=side_stream' "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_server.log" \
    | tee -a "$VAL_DIR/raw/${phase_id}_${ver}_r${rnd}_boot.txt" || true
  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
}

run_http_gates() {
  echo "=== [GATES] Running v0.8.0 HTTP Quality Gates (JSON 30/30, Tools 80/80, ViT, Verify Suite, Post-Idle Reprobe) ==="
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
    "$IMG_V080" \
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

  /usr/local/bin/llm-ab-bench \
    --url "http://127.0.0.1:${PORT}" \
    --model nemochonk-nano-95b-a7b \
    --label "v080_quality_gate" \
    --out "$VAL_DIR/raw" \
    --only quality

  if [ -f "/var/tmp/strigid-v071-validation/vit_bench.py" ]; then
    python3 /var/tmp/strigid-v071-validation/vit_bench.py "$PORT" v080_val "$VAL_DIR/raw/v080_vit_val.json"
  fi
  python3 "$VAL_DIR/strigid-verify-suite.py" --url "http://127.0.0.1:${PORT}" --check-vision \
    | tee "$VAL_DIR/raw/v080_verify_suite.txt"

  sleep 11
  curl -fsS "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"nemochonk-nano-95b-a7b","temperature":0,"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Reply ok."}]}' >/dev/null

  sudo podman logs strigid-abba-bench > "$VAL_DIR/raw/GATES_v0.8.0_server.log" 2>&1
  grep -E 'event=side_stream' "$VAL_DIR/raw/GATES_v0.8.0_server.log" | tee "$VAL_DIR/raw/v080_side_stream_longevity.txt" || true
  sudo podman rm -f strigid-abba-bench >/dev/null 2>&1 || true
}

if [ "$MODE" = "parity" ]; then
  run_parity
elif [ "$MODE" = "abba" ]; then
  run_phase "A1" "v0.7.2" "$IMG_V072" 1
  run_phase "B1" "v0.8.0" "$IMG_V080" 1
  run_phase "B2" "v0.8.0" "$IMG_V080" 2
  run_phase "A2" "v0.7.2" "$IMG_V072" 2
  run_http_gates
  python3 "$VAL_DIR/analyze_abba_validation.py" "$VAL_DIR/raw"
else
  run_parity
  run_phase "A1" "v0.7.2" "$IMG_V072" 1
  run_phase "B1" "v0.8.0" "$IMG_V080" 1
  run_phase "B2" "v0.8.0" "$IMG_V080" 2
  run_phase "A2" "v0.7.2" "$IMG_V072" 2
  run_http_gates
  python3 "$VAL_DIR/analyze_abba_validation.py" "$VAL_DIR/raw"
fi

date -u +"completed_utc=%Y-%m-%dT%H:%M:%SZ" | tee -a "$VAL_DIR/raw/host_and_provenance.txt"
echo "=== REQUESTED VALIDATION MODE (${MODE}) COMPLETED CLEANLY ==="
