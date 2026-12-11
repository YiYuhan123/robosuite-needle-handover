#!/usr/bin/env bash
# Set up a native Python environment for the robosuite handover demo.
#
#   ./scripts/setup_native.sh
#   source .venv/bin/activate
#   python demo/franka_handover.py --video demo/franka_handover.mp4
#
# Override the package index if pypi.org is slow/blocked:
#   PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple ./scripts/setup_native.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -m venv --help >/dev/null 2>&1; then
    echo "python venv module missing; using miniconda python if available"
    PYTHON_BIN="/home/tiger/ProgramFiles/miniconda3/bin/python"
fi

if [ ! -d .venv ]; then
    "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --upgrade pip setuptools wheel

# robosuite's setup.py requires mujoco>=3.3,<3.10 (3.10 changed mj_fullM).
# quadprog/mink are only needed by the GR1 whole-body IK example, so they are skipped.
pip install --no-deps \
    "numpy==1.26.4" "scipy==1.13.1" "numba==0.60.0" "llvmlite==0.43.0" \
    "mujoco==3.3.7" "Pillow==10.4.0" "opencv-python-headless==4.10.0.84" \
    "tqdm==4.66.5" "termcolor==2.4.0" "pytest==8.3.3" "pynput==1.7.7" \
    "imageio==2.35.1" "imageio-ffmpeg==0.5.1"

pip install \
    "typing_extensions>=4.6" absl-py "etils[epath]" glfw "PyOpenGL>=3.1.4" \
    pluggy iniconfig packaging

pip install --no-deps -e ./robosuite-master

echo
echo "Environment ready: $ROOT/.venv"
echo "Run: python demo/franka_handover.py --video demo/franka_handover.mp4"
