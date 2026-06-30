#!/bin/bash
set -euo pipefail

SRP="/data/home/adilet_tasbolat/srp"
PROJECT="${SRP}/project"
DATA="${SRP}/data"
OUT="${SRP}/output"
ASSETS="${SRP}/assets"

cd "${PROJECT}" && source "${SRP}/.venv/bin/activate"

echo "=== Step 1: Download Data ==="
python "${PROJECT}/01_download_data.py" --output-dir "${DATA}"

echo "=== Step 2: Convert KSC2 ==="
python "${PROJECT}/02_convert_ksc2.py" \
    --ksc2-only \
    --ksc2-dir "${DATA}/ksc2_extracted" \
    --fleurs-dir "${DATA}/fleurs" \
    --output-dir "${DATA}/dataset"

echo "=== Step 3: Extract FLEURS WAVs ==="
python "${PROJECT}/03_extract_fleurs.py" \
    --fleurs-dir "${DATA}/fleurs" \
    --output-dir "${DATA}/fleurs_raw"

echo "=== Step 4: Convert FLEURS ==="
python "${PROJECT}/04_convert_fleurs.py" \
    --fleurs-dir "${DATA}/fleurs" \
    --fleurs-raw-dir "${DATA}/fleurs_raw" \
    --output-dir "${DATA}/dataset"

echo "=== Step 5: Dataset Card ==="
mkdir -p "${ASSETS}"
cp "${PROJECT}/05_dataset.yaml" "${ASSETS}/"
export FAIRSEQ2_USER_ASSET_DIR="${ASSETS}"

echo "=== Step 6: Train ==="
bash "${PROJECT}/07_train.sh"

echo "=== Step 7: Evaluate ==="
# Find the latest checkpoint directory (e.g. step_20000)
LATEST_STEP=$(find "${OUT}" -maxdepth 3 -type d -name "step_*" | sort -V | tail -1 || true)
if [ -n "${LATEST_STEP}" ]; then
    MODEL_PT=$(find "${LATEST_STEP}/model" -name "sdp_00.pt" 2>/dev/null | head -1)
    if [ -n "${MODEL_PT}" ]; then
        python "${PROJECT}/08_evaluate.py" --checkpoint-path "${MODEL_PT}" \
            --fleurs-dir "${DATA}/fleurs" --output "${OUT}/eval.json"
    else
        echo "No model checkpoint found in ${LATEST_STEP}, using pretrained model"
        python "${PROJECT}/08_evaluate.py" --model-name omniASR_CTC_300M \
            --fleurs-dir "${DATA}/fleurs" --output "${OUT}/eval.json"
    fi
else
    echo "No checkpoints found, using pretrained model"
    python "${PROJECT}/08_evaluate.py" --model-name omniASR_CTC_300M \
        --fleurs-dir "${DATA}/fleurs" --output "${OUT}/eval.json"
fi
echo "Done! Output: ${OUT}"
