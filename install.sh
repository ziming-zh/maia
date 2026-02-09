#!/usr/bin/env bash
set -eo pipefail

# ------------------------------------------------------------------------------
# 1. Create and activate MAIA conda environment
# ------------------------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "maia"; then
    conda env update -n maia -f environment.yml --prune
else
    conda env create -f environment.yml
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate maia

# ------------------------------------------------------------------------------
# 2. Install PyTorch (specific CUDA version) and related packages
#    Adjust CUDA version (cu121) if necessary
# ------------------------------------------------------------------------------
# `setuptools>=82` dropped `pkg_resources`, but CLIP's setup.py still imports it.
python -m pip install --upgrade "setuptools<82" wheel
uv pip install -r pyproject.toml

# GroundingDINO's setup requires torch import at metadata time.
python - <<'PY'
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("torch") is None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "uv",
            "pip",
            "install",
            "--index-url",
            "https://download.pytorch.org/whl/cu121",
            "torch==2.5.1+cu121",
            "torchvision==0.20.1+cu121",
            "torchaudio==2.5.1+cu121",
        ]
    )
PY

mkdir -p utils/FairFace/fair_face_models
FAIRFACE_MODEL_PATH="utils/FairFace/fair_face_models/fairface_alldata_20191111.pt"
FAIRFACE_GDRIVE_URL="https://drive.google.com/uc?id=113QMzQzkBDmYMs9LwzvD-jxEZdBQ5J4X"
DOWNLOAD_FAIRFACE="${DOWNLOAD_FAIRFACE:-0}"

if [ ! -f "$FAIRFACE_MODEL_PATH" ]; then
    if [ "$DOWNLOAD_FAIRFACE" = "1" ]; then
        python -m pip install gdown
        if ! gdown "$FAIRFACE_GDRIVE_URL" -O "$FAIRFACE_MODEL_PATH"; then
            echo "Warning: failed to download FairFace weights via gdown."
            echo "Continuing without FairFace weights."
        fi
    else
        echo "Skipping FairFace weights download (DOWNLOAD_FAIRFACE=0)."
        echo "If needed later, download to: $FAIRFACE_MODEL_PATH"
    fi
fi

# ------------------------------------------------------------------------------
# 4. Setup Grounded-Segment-Anything (GroundingDINO + SAM)
# ------------------------------------------------------------------------------
export AM_I_DOCKER="False"
export BUILD_WITH_CUDA="True"
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export CC="$(which gcc)"
export CXX="$(which g++)"

if [ ! -d synthetic_neurons_dataset/Grounded-Segment-Anything/.git ]; then
    git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git synthetic_neurons_dataset/Grounded-Segment-Anything
fi
cd synthetic_neurons_dataset/Grounded-Segment-Anything
uv pip install ./segment_anything
uv pip install -e ./GroundingDINO --no-build-isolation

wget "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
wget "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"

# ------------------------------------------------------------------------------
# 5. Install Hugging Face libraries (latest versions)
# ------------------------------------------------------------------------------
uv pip install git+https://github.com/huggingface/transformers.git
uv pip install git+https://github.com/huggingface/diffusers.git
