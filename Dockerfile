FROM python:3.12-slim

ARG COMFYUI_VERSION=v0.47.0
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 CC=gcc TRITON_CACHE_DIR=/runpod-volume/cache/triton

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates libgl1 libglib2.0-0 gcc g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# Recent ComfyUI needed for int8 weights; it wants torch built for CUDA 13.
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

RUN git clone --depth 1 --branch ${COMFYUI_VERSION} https://github.com/comfyanonymous/ComfyUI /comfyui \
    && pip install -r /comfyui/requirements.txt \
    && pip install runpod requests websocket-client

COPY worker/extra_model_paths.yaml /comfyui/extra_model_paths.yaml
COPY prompts/rewriter.txt /rewriter.txt
COPY worker/handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
