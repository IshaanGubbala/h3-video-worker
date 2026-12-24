"""Runpod serverless worker: image edit / text-to-image (diffusers).

The model id comes from the EDIT_MODEL_REPO env var (not hard-coded). Weights are
downloaded to container disk at worker start (fast on Runpod, ~30 s), then loaded
to the GPU once and reused across jobs.

Input:
  prompt        str   required
  image         str   base64 (optionally a data: URL) source image; omit for text-to-image
  images        list  several base64 reference images (first one sets the output shape)
  seed          int   -1 / missing = random. Image i of `count` uses seed+i
  count         int   1..4 images per job (default 1)
  width,height  int   only for text-to-image (default 1024x1024)
  format        str   "jpeg" (default) or "png"
  ping          bool  returns immediately (used to pre-warm a worker)

Output: {"images": [b64...], "mime", "seeds", "width", "height", "timings"}
"""
import base64
import gc
import io
import math
import os
import random
import threading
import time
import traceback

import runpod
import torch
from PIL import Image

MODEL_REPO = os.environ.get("EDIT_MODEL_REPO", "")
MODEL_DIR = os.environ.get("EDIT_MODEL_DIR", "/models/edit")
MAX_PIXELS = int(os.environ.get("EDIT_MAX_PIXELS", str(1024 * 1024)))
MAX_SIDE = 2048
MAX_RESPONSE_B64 = 9 * 1024 * 1024  # /run results are capped around 10 MB

PIPE = None
LOAD_ERROR = None
LOAD_SECONDS = {}
LOCK = threading.Lock()


def load():
    global PIPE, LOAD_ERROR
    try:
        if not MODEL_REPO:
            raise RuntimeError("EDIT_MODEL_REPO is not set")
        t = time.time()
        if not os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
            from huggingface_hub import snapshot_download
            snapshot_download(MODEL_REPO, local_dir=MODEL_DIR)
        LOAD_SECONDS["download"] = round(time.time() - t, 1)
        t = time.time()
        from diffusers import QwenImage21Pipeline
        PIPE = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("cuda")
        LOAD_SECONDS["load"] = round(time.time() - t, 1)
        print("model ready", LOAD_SECONDS, flush=True)
    except Exception as e:  # keep the worker alive so jobs report the reason
        LOAD_ERROR = f"{type(e).__name__}: {e}"
        traceback.print_exc()


def decode_image(s):
    if "," in s[:64] and s.startswith("data:"):
        s = s.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(s)))
    img.load()
    return img.convert("RGBA")


def fit_size(w, h):
    """Output size near MAX_PIXELS, same aspect as the source, multiples of 16."""
    s = math.sqrt(MAX_PIXELS / float(w * h))
    nw, nh = w * s, h * s
    cap = MAX_SIDE / max(nw, nh)
    if cap < 1:
        nw, nh = nw * cap, nh * cap
    return max(256, int(round(nw / 16)) * 16), max(256, int(round(nh / 16)) * 16)


def encode(im, fmt):
    buf = io.BytesIO()
    im = im.convert("RGB")
    if fmt == "png":
        im.save(buf, "PNG")
    else:
        im.save(buf, "JPEG", quality=93, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode()


def handler(job):
    inp = job.get("input") or {}
    if inp.get("ping"):
        return {"ok": True, "ready": PIPE is not None, "error": LOAD_ERROR, "load": LOAD_SECONDS}
    if LOAD_ERROR:
        return {"error": "worker failed to start: " + LOAD_ERROR}
    prompt = (inp.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}

    try:
        raw = inp.get("images") or ([inp["image"]] if inp.get("image") else [])
        images = [decode_image(x) for x in raw[:10]]
    except Exception as e:
        return {"error": f"could not read image: {e}"}

    if images:
        # The pipeline needs every reference at its working size; a source that is
        # smaller or larger than the output is scrambled otherwise.
        sized = []
        for im in images:
            sw, sh = fit_size(*im.size)
            sized.append(im if im.size == (sw, sh) else im.resize((sw, sh), Image.LANCZOS))
        images = sized
        width, height = images[0].size
    else:
        width = max(256, min(MAX_SIDE, int(inp.get("width") or 1024) // 16 * 16))
        height = max(256, min(MAX_SIDE, int(inp.get("height") or 1024) // 16 * 16))

    count = max(1, min(4, int(inp.get("count") or 1)))
    seed = inp.get("seed")
    seed = random.randint(0, 2**31 - 1) if seed in (None, "", -1, "-1") else int(seed)
    fmt = "png" if inp.get("format") == "png" else "jpeg"

    outs, seeds, times = [], [], []
    with LOCK:
        for i in range(count):
            s = seed + i
            kw = dict(prompt=prompt, width=width, height=height, use_kv_cache=True,
                      generator=torch.Generator("cpu").manual_seed(s))
            if images:
                kw["image"] = images[0] if len(images) == 1 else images
            t = time.time()
            try:
                im = PIPE(**kw).images[0]
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                return {"error": f"GPU out of memory at {width}x{height}; use a smaller image"}
            torch.cuda.synchronize()
            times.append(round(time.time() - t, 1))
            outs.append(im)
            seeds.append(s)
        torch.cuda.empty_cache()

    enc = [encode(im, fmt) for im in outs]
    if fmt == "png" and sum(len(e) for e in enc) > MAX_RESPONSE_B64:
        fmt = "jpeg"
        enc = [encode(im, fmt) for im in outs]
    return {"images": enc, "mime": "image/png" if fmt == "png" else "image/jpeg", "seeds": seeds,
            "width": width, "height": height, "timings": {"per_image": times, **LOAD_SECONDS}}


load()
runpod.serverless.start({"handler": handler})
