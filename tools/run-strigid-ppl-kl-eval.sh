#!/usr/bin/env bash
# Reproducible paired pure-autoregressive (AR) Perplexity (PPL) and exact
# 262,144-vocabulary FP64 KL-divergence evaluation for Strigid v0.5.0 on
# AMD Strix Halo (gfx1151).
#
# Compares:
#   1. Q8_0 control:      NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf
#   2. Aggressive IQ4_NL: NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf
#   3. Safe IQ4_NL:       NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Safe-MTP.gguf (if staged)
#
# Requirements enforced by `/usr/local/bin/strigid-ppl-eval`:
#   - Exact same v0.5.0 binary (`IMAGE`, default `localhost/strigid:v0.5.0`)
#   - Pure autoregressive trunk-only forward mode (`mtp_model = {}`, speculative/MTP OFF)
#   - Full unscreened 262,144-vocab float32 logits (`ScreenHead` OFF, `screen = std::nullopt`)
#   - Exact IEEE-754 FP64 log-softmax, NLL, PPL, KL(P_Q8 || P_IQ4), and top-1 agreement

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/nemochonk-nano-95b-a7b}"
SCRATCH_DIR="${SCRATCH_DIR:-/models/.strigid-ppl-scratch}"
WORK_DIR="${WORK_DIR:-/var/tmp/strigid-ppl}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/results}"
REPO_DIR="${REPO_DIR:-/var/tmp/strigid-src}"
IMAGE="${IMAGE:-localhost/strigid:v0.5.0}"
MODE="${MODE:-both}"
CHUNK_LEN="${CHUNK_LEN:-512}"
BATCH="${BATCH:-8}"
CODE_MAX_CHUNKS="${CODE_MAX_CHUNKS:-64}"
DECODE_WIKI_CHUNKS="${DECODE_WIKI_CHUNKS:-64}"

Q8_GGUF="${Q8_GGUF:-NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0-MTP.gguf}"
AGGR_GGUF="${AGGR_GGUF:-NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Aggressive-MTP.gguf}"
SAFE_GGUF="${SAFE_GGUF:-NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ4NL-Safe-MTP.gguf}"

WIKI_SHA256="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"

mkdir -p "${WORK_DIR}"
sudo -n mkdir -p "${OUT_DIR}" "${SCRATCH_DIR}"
sudo -n chown -R "$(id -u):$(id -g)" "${WORK_DIR}" "${OUT_DIR}" "${SCRATCH_DIR}"
chmod 0777 "${OUT_DIR}" "${SCRATCH_DIR}"
cleanup() {
  sudo -n rm -rf "${SCRATCH_DIR}" 2>/dev/null || true
}
trap cleanup EXIT

# 1. Verify WikiText-2 raw test split (wikitext-2-raw-v1 / wiki.test.raw)
if [ ! -s "${WORK_DIR}/wiki.test.raw" ]; then
  python3 - "${WORK_DIR}/wiki.test.raw" << 'PY'
import io, sys, urllib.request, zipfile
out_path = sys.argv[1]
url = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
req = urllib.request.Request(url, headers={"User-Agent": "strigid-ppl-eval/0.5.0"})
data = urllib.request.urlopen(req, timeout=60).read()
zf = zipfile.ZipFile(io.BytesIO(data))
with open(out_path, "wb") as fh:
    fh.write(zf.read("wikitext-2-raw/wiki.test.raw"))
PY
fi
ACTUAL_WIKI_SHA="$(sha256sum "${WORK_DIR}/wiki.test.raw" | awk '{print $1}')"
if [ "${ACTUAL_WIKI_SHA}" != "${WIKI_SHA256}" ]; then
  echo "FATAL: wiki.test.raw SHA-256 mismatch (${ACTUAL_WIKI_SHA} != ${WIKI_SHA256})" >&2
  exit 1
fi

# 2. Assemble deterministic fixed Systems Code Corpus (C++20, HIP, Rust, Python)
python3 - "${REPO_DIR}" "${WORK_DIR}/code_corpus_fixed.txt" << 'PY'
import hashlib, pathlib, sys

repo = pathlib.Path(sys.argv[1])
out_file = pathlib.Path(sys.argv[2])
# Pinned ordered list of MIT source files (C++20, HIP, Rust, Python)
rel_files = [
    "engine/src/models/nemochonk_nano/nemochonk_config.hpp",
    "engine/src/models/nemochonk_nano/nemochonk_config.cpp",
    "engine/src/models/nemochonk_nano/nemochonk_weights.hpp",
    "engine/src/models/nemochonk_nano/nemochonk_weights.cpp",
    "engine/src/models/nemochonk_nano/strigid_speculative_lookup.hpp",
    "engine/src/models/nemochonk_nano/strigid_speculative_lookup.cpp",
    "engine/src/models/nemochonk_nano/hip/nemochonk_kernels.hpp",
    "engine/src/models/nemochonk_nano/hip/nemochonk_draft_head.hip",
    "engine/src/models/nemochonk_nano/hip/nemochonk_head_screen.hip",
    "engine/src/cli/dispatch/src/dispatch.rs",
    "engine/src/cli/dispatch/src/parser.rs",
    "tools/strigid-ngram-build.cpp",
    "tools/strigid-quantize-dense.cpp",
    "tools/strigid-verify-suite.py",
]
parts = []
for rel in rel_files:
    p = repo / rel
    text = p.read_text(encoding="utf-8")
    parts.append(f"// === FILE: {rel} ===\n{text}\n")
blob = "\n".join(parts).encode("utf-8")
out_file.write_bytes(blob)
print(f"Built fixed code corpus: {len(rel_files)} files, {len(blob)} bytes, sha256={hashlib.sha256(blob).hexdigest()}")
PY
CODE_SHA256="$(sha256sum "${WORK_DIR}/code_corpus_fixed.txt" | awk '{print $1}')"

IMG_ID="$(sudo -n podman image inspect "${IMAGE}" --format '{{.Id}}')"
echo "=================================================================="
echo "Strigid v0.5.0 Paired Pure-AR Perplexity & Full-Vocab KL Benchmark"
echo "  Image:          ${IMAGE} (${IMG_ID:0:12})"
echo "  Mode:           ${MODE} (speculative/MTP=off, ScreenHead=off)"
echo "  Chunk length:   ${CHUNK_LEN} (batch=${BATCH})"
echo "  WikiText-2 SHA: ${ACTUAL_WIKI_SHA}"
echo "  Code Corpus SHA:${CODE_SHA256}"
echo "=================================================================="

run_ppl_container() {
  local scratch_mount="$1"
  shift
  sudo -n podman run --rm \
    --user 0:0 \
    --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=-1:-1 \
    -v "${MODEL_DIR}:/models:ro" \
    -v "${WORK_DIR}:/work:ro" \
    -v "${OUT_DIR}:/out" \
    -v "${scratch_mount}" \
    --entrypoint /bin/sh \
    "${IMAGE}" \
    -c 'eval "$(grep -E "^(LD_LIBRARY_PATH=|export LD_LIBRARY_PATH)" "$(readlink -f /usr/local/bin/gufo)" || true)"; exec /usr/local/bin/strigid-ppl-eval "$@"' \
    strigid-ppl-eval "$@"
}

run_eval() {
  local eval_mode="$1"
  local corpus_tag="$2"
  local text_file="$3"
  local max_chunks="$4"
  local ref_file="/scratch/${corpus_tag}_${eval_mode}_q8_ref.f32"

  echo "--- [${corpus_tag} | mode=${eval_mode}] Arm 1: Q8_0 Control (${Q8_GGUF}) ---"
  run_ppl_container "${SCRATCH_DIR}:/scratch" \
    --model "/models/${Q8_GGUF}" \
    --text "/work/${text_file}" \
    --label "${corpus_tag}_${eval_mode}_q8_0" \
    --mode "${eval_mode}" \
    --chunk-len "${CHUNK_LEN}" \
    --max-chunks "${max_chunks}" \
    --batch "${BATCH}" \
    --write-ref-logits "${ref_file}" \
    --out-json "/out/ppl_${corpus_tag}_${eval_mode}_q8_0.json" \
    2>&1 | tee "${OUT_DIR}/ppl_${corpus_tag}_${eval_mode}_q8_0.log"

  echo "--- [${corpus_tag} | mode=${eval_mode}] Arm 2: Aggressive IQ4_NL (${AGGR_GGUF}) ---"
  run_ppl_container "${SCRATCH_DIR}:/scratch:ro" \
    --model "/models/${AGGR_GGUF}" \
    --text "/work/${text_file}" \
    --label "${corpus_tag}_${eval_mode}_iq4nl_aggressive" \
    --mode "${eval_mode}" \
    --chunk-len "${CHUNK_LEN}" \
    --max-chunks "${max_chunks}" \
    --batch "${BATCH}" \
    --read-ref-logits "${ref_file}" \
    --out-json "/out/ppl_${corpus_tag}_${eval_mode}_iq4nl_aggressive.json" \
    2>&1 | tee "${OUT_DIR}/ppl_${corpus_tag}_${eval_mode}_iq4nl_aggressive.log"

  if [ -f "${MODEL_DIR}/${SAFE_GGUF}" ]; then
    echo "--- [${corpus_tag} | mode=${eval_mode}] Arm 3: Safe IQ4_NL (${SAFE_GGUF}) ---"
    run_ppl_container "${SCRATCH_DIR}:/scratch:ro" \
      --model "/models/${SAFE_GGUF}" \
      --text "/work/${text_file}" \
      --label "${corpus_tag}_${eval_mode}_iq4nl_safe" \
      --mode "${eval_mode}" \
      --chunk-len "${CHUNK_LEN}" \
      --max-chunks "${max_chunks}" \
      --batch "${BATCH}" \
      --read-ref-logits "${ref_file}" \
      --out-json "/out/ppl_${corpus_tag}_${eval_mode}_iq4nl_safe.json" \
      2>&1 | tee "${OUT_DIR}/ppl_${corpus_tag}_${eval_mode}_iq4nl_safe.log"
  else
    echo "--- [${corpus_tag} | mode=${eval_mode}] Safe IQ4_NL (${SAFE_GGUF}) not on disk; skipping Arm 3 ---"
  fi

  sudo -n rm -f "${SCRATCH_DIR}/${corpus_tag}_${eval_mode}_q8_ref.f32"
}

if [ "${MODE}" = "prefill" ] || [ "${MODE}" = "both" ]; then
  # Full WikiText-2 test split (572 x 512 = 292,864 tokens) & Fixed Code Corpus (64 x 512 = 32,768 tokens)
  run_eval "prefill" "wikitext2" "wiki.test.raw" 0
  run_eval "prefill" "code32k" "code_corpus_fixed.txt" "${CODE_MAX_CHUNKS}"
fi

if [ "${MODE}" = "decode" ]; then
  run_eval "decode" "wikitext2" "wiki.test.raw" 0
  run_eval "decode" "code32k" "code_corpus_fixed.txt" "${CODE_MAX_CHUNKS}"
elif [ "${MODE}" = "both" ]; then
  # Step-by-step rows=1 GemvQ8 + ColGemvQ8 decode kernel verification (64 chunks = 32,768 tokens each)
  run_eval "decode" "wikitext2_64c" "wiki.test.raw" "${DECODE_WIKI_CHUNKS}"
  run_eval "decode" "code32k" "code_corpus_fixed.txt" "${CODE_MAX_CHUNKS}"
fi

echo "Completed paired PPL + KL evaluation. Artifacts in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
