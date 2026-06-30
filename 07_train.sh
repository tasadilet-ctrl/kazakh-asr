#!/bin/bash
# Step 7: Launch training
# Usage: bash 07_train.sh

set -euo pipefail

SRP_DIR="/data/home/adilet_tasbolat/srp"
PROJECT_DIR="${SRP_DIR}/project"
OUTPUT_DIR="${SRP_DIR}/output"
ASSET_DIR="${SRP_DIR}/assets"

# Setup
cd "${SRP_DIR}"
source "${SRP_DIR}/.venv/bin/activate"

# Memory management to avoid fragmentation
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Create asset directory structure and copy dataset card
mkdir -p "${ASSET_DIR}/cards/datasets"
cp "${PROJECT_DIR}/05_dataset.yaml" "${ASSET_DIR}/cards/datasets/kazakh_asr_dataset.yaml"

# Clear fairseq2 cache to avoid stale asset errors
rm -rf ~/.cache/fairseq2/assets

# Set environment variable for fairseq2 to find our dataset card
export FAIRSEQ2_USER_ASSET_DIR="${ASSET_DIR}"

# Clone omnilingual-asr repo if not already cloned
if [ ! -d "${SRP_DIR}/omnilingual-asr" ]; then
    echo "Cloning omnilingual-asr repo..."
    git clone https://github.com/facebookresearch/omnilingual-asr.git "${SRP_DIR}/omnilingual-asr"
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Launch training from the omnilingual-asr repo root
cd "${SRP_DIR}/omnilingual-asr"
echo "Starting training..."
python -m workflows.recipes.wav2vec2.asr \
    "${OUTPUT_DIR}" \
    --config-file "${PROJECT_DIR}/06_train.yaml"

echo "Training complete! Output: ${OUTPUT_DIR}"
