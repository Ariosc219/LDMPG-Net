#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="LDMPG-Net"
PYTHON_VERSION="3.10.20"
TORCH_VERSION="2.7.1"
TORCHVISION_VERSION="0.22.1"
TORCHAUDIO_VERSION="2.7.1"
CUDA_TAG="cu128"

# Make `conda activate` available when this script is run from a fresh shell.
source "$(conda info --base)/etc/profile.d/conda.sh"

conda create --name "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
conda activate "${ENV_NAME}"

python -m pip install --upgrade \
  pip==26.0.1 \
  setuptools==80.9.0 \
  wheel==0.46.3

# Match the CUDA 12.8 PyTorch build used by the server reference environment.
python -m pip install \
  "torch==${TORCH_VERSION}" \
  "torchvision==${TORCHVISION_VERSION}" \
  "torchaudio==${TORCHAUDIO_VERSION}" \
  --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

# Match the compiled PyG extensions on the server. PyTorch 2.7.x uses the
# torch-2.7.0 wheel repository published by PyTorch Geometric.
python -m pip install \
  pyg_lib==0.5.0 \
  torch_scatter==2.1.2 \
  torch_sparse==0.6.18 \
  torch_cluster==1.6.3 \
  torch_spline_conv==1.2.2 \
  -f "https://data.pyg.org/whl/torch-2.7.0+${CUDA_TAG}.html"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
