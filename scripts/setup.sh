#!/bin/bash
# setup.sh: everything dupcheck.py needs, inside this folder. Run once.
#   - a Python environment in .venv with numpy and torch (CPU is enough: a one-minute reel takes about 20 s);
#   - Meta's public copy-detection model sscd_disc_mixup (about 95 MB) from the SSCD project's own download link,
#     https://github.com/facebookresearch/sscd-copy-detection (MIT license). The model is not part of this repository.
# After it: .venv/bin/python scripts/dupcheck.py --help
set -euo pipefail
cd "$(dirname "$0")/.."

command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || {
  echo "ffmpeg is missing. macOS: brew install ffmpeg · Ubuntu: sudo apt install ffmpeg · Windows: winget install ffmpeg"; exit 1; }
PY="$(command -v python3 || command -v python)" || { echo "Python 3 is missing"; exit 1; }

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet numpy torch

mkdir -p models
M=models/sscd_disc_mixup.torchscript.pt
if [ ! -s "$M" ]; then
  echo "downloading the model (about 95 MB)…"
  curl -fL --retry 3 -o "$M.part" https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt
  mv "$M.part" "$M"
fi

.venv/bin/python - <<'EOF'
import numpy as np, sys
sys.path.insert(0, "scripts")
import dupcheck
out = dupcheck.load_model()(np.zeros((1, 3, 512, 288), dtype=np.float32))
assert out.shape == (1, 512), out.shape
print("ready: the model answers with", out.shape[1], "numbers per frame")
EOF
