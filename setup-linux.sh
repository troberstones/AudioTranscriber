#!/bin/bash
# Linux + NVIDIA setup, for running grader_worker.py on a GPU server (the
# grader VM's RTX 5090). macOS uses setup.sh instead.
#
# Needs: python3.11+ with venv, ffmpeg, and an NVIDIA driver new enough for
# CUDA 12.8 (`nvidia-smi` shows "CUDA Version: 12.8" or later) — the 5090 is
# Blackwell (sm_120), which older CUDA builds of PyTorch and CTranslate2
# can't run. Nothing here needs root; ask an admin for ffmpeg if it's missing.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-$(command -v python3.11 || command -v python3.12 || command -v python3)}"
echo "==> Using $PYTHON ($("$PYTHON" --version))"

if ! command -v ffmpeg >/dev/null; then
  echo "!!! ffmpeg is not installed (sudo apt install ffmpeg). The worker's self-test will fail until it is." >&2
fi
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "!!! nvidia-smi not found: no NVIDIA driver, so this will run on the CPU (slowly)." >&2
fi

echo "==> Creating virtual environment..."
"$PYTHON" -m venv venv
source venv/bin/activate
pip install --upgrade pip

echo "==> Installing PyTorch (CUDA 12.8, for Blackwell)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "==> Installing project dependencies..."
pip install -r requirements.txt

# CTranslate2 (under faster-whisper) loads cuBLAS and cuDNN from the system
# library path, but they arrive here as pip wheels next to torch. Point at
# them in worker.env, which grader-worker.service reads.
LIBS="$(python - <<'PY'
import os
paths = []
for mod in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
    try:
        m = __import__(mod, fromlist=["_"])
        paths.append(os.path.dirname(m.__file__))
    except ImportError:
        pass
print(":".join(paths))
PY
)"
echo "LD_LIBRARY_PATH=$LIBS" > worker.env
echo "==> Wrote worker.env (LD_LIBRARY_PATH for cuBLAS/cuDNN)"

cat <<'NEXT'

==> Setup complete. Next:

  1. config.yaml (cp config.example.yaml config.yaml):
       hf_token     — https://huggingface.co/settings/tokens, after accepting
                      https://huggingface.co/pyannote/speaker-diarization-3.1
                      https://huggingface.co/pyannote/segmentation-3.0
       grader.url   — https://127.0.0.1:<PORT> on the grader VM (verify_tls: false
                      is allowed for 127.0.0.1 only)
       grader.worker_token — on the grader host: npm run worker -- add <name>

  2. Ollama, for drafting feedback (https://ollama.com/download/linux), then
     `ollama pull qwen3.6`. Leave OLLAMA_HOST unset: it must listen on
     127.0.0.1 only, since it has no authentication.

  3. Check everything, including a CUDA smoke test:
       set -a; . ./worker.env; set +a; venv/bin/python grader_worker.py --check

  4. grader's deploy installs and starts grader-worker.service once
     venv/bin/python and grader_worker.py exist here.
NEXT
