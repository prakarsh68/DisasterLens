# DisasterLens on Hugging Face Spaces (Docker SDK), CPU only.
# Built from the staging folder written by `python scripts/build_space.py` (see configs/deploy.yaml):
# code + configs + fp16 checkpoints + face model + demo images. One container runs both processes:
#   FastAPI (127.0.0.1:8000, internal)  <-  Streamlit dashboard (0.0.0.0:7860, public)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV (face blur, Grad-CAM overlays) needs these shared libraries even in its headless build.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU wheels of PyTorch first (much smaller than the CUDA build), then the runtime requirements.
COPY --chown=user requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY --chown=user . .
RUN chmod +x start.sh

USER user
ENV HOME=/home/user \
    PYTHONPATH=/home/user/app/src \
    API_URL=http://127.0.0.1:8000 \
    DISASTERLENS_DEVICE=cpu \
    OMP_NUM_THREADS=2 \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 7860
CMD ["./start.sh"]
