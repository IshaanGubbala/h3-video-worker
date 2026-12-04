"""Runpod serverless worker: MiniMax H3 image-to-video (and text-to-video) via headless ComfyUI.

Input (job["input"]):
  prompt        str   required
  image         str   optional base64 (data URI ok) first frame; omit for text-to-video
  seconds       float default 5   (clip length, 24 fps)
  width/height  int   default 1280x704, snapped to multiples of 32
  seed          int   default random
  steps         int   default 8 (merge has LightX2V turbo baked in)
  shift_video   float default 12
  shift_audio   float default 3
  lora          str   optional filename in /runpod-volume/models/loras ("" or omitted = none)
  lora_strength float default 1.0
  list_loras    bool  if true, only return {"loras": [...]}
  warmup        bool  if true, start ComfyUI and run a tiny 1-step clip so models sit in VRAM
Env: COMFY_ARGS = extra ComfyUI CLI flags (space separated), e.g. "--fast"
Env: H3_UNET, H3_CLIP, H3_VAE, H3_AUDIO_VAE = model filenames on the volume (required)
Output: {"video": <base64 mp4>, "mime": "video/mp4", "seed", "width", "height", "frames", "seconds_taken", "loras"}
"""
import base64
import json
import os
import random
import subprocess
import time
import uuid

import requests
import runpod
import websocket

COMFY_DIR = "/comfyui"
HOST = "127.0.0.1:8188"
LOG = "/tmp/comfyui.log"

# Model filenames come from endpoint env vars (files live on the network volume).
UNET = os.environ.get("H3_UNET", "")
CLIP = os.environ.get("H3_CLIP", "")
VAE_VIDEO = os.environ.get("H3_VAE", "")
VAE_AUDIO = os.environ.get("H3_AUDIO_VAE", "")
LORA_DIR = "/runpod-volume/models/loras"
MAX_OUTPUT_B64 = 19 * 1024 * 1024

_proc = subprocess.Popen(
    ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
     "--disable-auto-launch", "--disable-metadata",
     "--extra-model-paths-config", f"{COMFY_DIR}/extra_model_paths.yaml"]
    + os.environ.get("COMFY_ARGS", "").split(),
    cwd=COMFY_DIR, stdout=open(LOG, "w"), stderr=subprocess.STDOUT,
)


def log_tail(n=60):
    try:
        with open(LOG) as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def wait_for_comfy(timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        if _proc.poll() is not None:
            raise RuntimeError("ComfyUI exited during startup:\n" + log_tail())
        try:
            if requests.get(f"http://{HOST}/system_stats", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError("ComfyUI did not start in time:\n" + log_tail())


def snap32(v):
    return max(256, min(1920, int(round(float(v) / 32)) * 32))


def frame_count(seconds):
    n = max(5, round(float(seconds) * 24))
    return n + (5 - n % 17) % 17


def build_workflow(prompt, image_name, width, height, length, seed, steps, shift_v, shift_a,
                   lora=None, lora_strength=1.0):
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": shift_v, "shift_audio": shift_a}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_VIDEO}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_AUDIO}},
        "7": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
            "width": width, "height": height, "length": length}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["7", 0]}},
        "12": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["8", 0], "guider": ["11", 0], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["7", 1]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "15": {"class_type": "CreateVideo", "inputs": {"images": ["13", 0], "audio": ["14", 0], "fps": 24.0}},
        "16": {"class_type": "SaveVideo", "inputs": {"video": ["15", 0], "filename_prefix": "h3/out", "format": "mp4"}},
    }
    if lora:
        wf["17"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": lora, "strength_model": lora_strength}}
        wf["2"]["inputs"]["model"] = ["17", 0]
    if image_name:
        wf["6"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        wf["7"]["inputs"]["first_frame"] = ["6", 0]
    return wf


def save_input_image(b64):
    if "," in b64[:100]:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    name = f"in_{uuid.uuid4().hex}.png"
    os.makedirs(f"{COMFY_DIR}/input", exist_ok=True)
    with open(f"{COMFY_DIR}/input/{name}", "wb") as f:
        f.write(raw)
    return name


def find_outputs(history_entry):
    files = []
    for node_out in history_entry.get("outputs", {}).values():
        for items in node_out.values():
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and it.get("filename"):
                        files.append(it)
    return files


def run_prompt(job, workflow):
    client_id = uuid.uuid4().hex
    ws = websocket.WebSocket()
    ws.connect(f"ws://{HOST}/ws?clientId={client_id}", timeout=30)
    r = requests.post(f"http://{HOST}/prompt", json={"prompt": workflow, "client_id": client_id}, timeout=30)
    if not r.ok:
        raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:2000]}")
    prompt_id = r.json()["prompt_id"]

    ws.settimeout(15)
    last_sent = 0
    timings, cur, t_cur = {}, None, time.time()
    deadline = time.time() + 3600
    while time.time() < deadline:
        try:
            msg = ws.recv()
        except websocket.WebSocketTimeoutException:
            if _proc.poll() is not None:
                raise RuntimeError("ComfyUI crashed:\n" + log_tail())
            continue
        if not isinstance(msg, str):
            continue
        m = json.loads(msg)
        t, d = m.get("type"), m.get("data", {})
        if d.get("prompt_id") not in (None, prompt_id):
            continue
        if t == "progress" and time.time() - last_sent > 2:
            runpod.serverless.progress_update(job, {"stage": "sampling" if d.get("node") == "12" else "working",
                                                    "value": d.get("value"), "max": d.get("max")})
            last_sent = time.time()
        if t == "executing":
            now = time.time()
            if cur:
                timings[cur] = round(timings.get(cur, 0) + now - t_cur, 2)
            cur, t_cur = d.get("node"), now
        if t == "executing" and d.get("node") and time.time() - last_sent > 2:
            stage = {"1": "loading video model", "3": "loading text encoder", "7": "encoding prompt + image",
                     "12": "sampling", "13": "decoding video", "14": "decoding audio", "16": "encoding mp4"}.get(d["node"])
            if stage:
                runpod.serverless.progress_update(job, {"stage": stage})
                last_sent = time.time()
        elif t == "execution_error":
            raise RuntimeError(f"{d.get('exception_type')}: {d.get('exception_message')} (node {d.get('node_type')})")
        elif t == "execution_success" or (t == "executing" and d.get("node") is None):
            break
    ws.close()

    hist = requests.get(f"http://{HOST}/history/{prompt_id}", timeout=30).json().get(prompt_id, {})
    status = hist.get("status", {})
    if status.get("status_str") == "error":
        raise RuntimeError("ComfyUI execution error: " + json.dumps(status.get("messages"))[:2000])
    names = {"1": "load_unet", "3": "load_clip", "4": "load_vae", "5": "load_audio_vae", "7": "encode",
             "12": "sample", "13": "decode_video", "14": "decode_audio", "16": "save_mp4", "17": "lora"}
    return find_outputs(hist), {names.get(k, k): v for k, v in timings.items() if v >= 0.05}


def list_loras():
    if not os.path.isdir(LORA_DIR):
        return []
    return sorted(f for f in os.listdir(LORA_DIR) if f.endswith(".safetensors"))


def handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
    prompt = (inp.get("prompt") or "").strip()
    if inp.get("list_loras"):
        return {"loras": list_loras()}
    missing = [k for k, v in (("H3_UNET", UNET), ("H3_CLIP", CLIP), ("H3_VAE", VAE_VIDEO), ("H3_AUDIO_VAE", VAE_AUDIO)) if not v]
    if missing:
        return {"error": "endpoint env vars not set: " + ", ".join(missing)}
    if inp.get("warmup"):
        wait_for_comfy()
        t_comfy = round(time.time() - t0, 1)
        outputs, timings = run_prompt(job, build_workflow("warmup", None, 256, 256, 17, 0, 1, 12.0, 3.0))
        for o in outputs:
            try:
                os.remove(os.path.join(COMFY_DIR, o.get("type", "output"), o.get("subfolder", ""), o["filename"]))
            except OSError:
                pass
        return {"warm": True, "comfy_start": t_comfy, "timings": timings,
                "seconds_taken": round(time.time() - t0, 1), "loras": list_loras()}
    if not prompt:
        return {"error": "prompt is required"}
    width, height = snap32(inp.get("width", 1280)), snap32(inp.get("height", 704))
    seconds = min(15.0, max(0.5, float(inp.get("seconds", 5))))
    length = frame_count(seconds)
    seed = int(inp.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**48)
    steps = int(inp.get("steps", 8))

    runpod.serverless.progress_update(job, {"stage": "starting ComfyUI"})
    wait_for_comfy()
    t_comfy = round(time.time() - t0, 1)

    image_name = save_input_image(inp["image"]) if inp.get("image") else None
    wf = build_workflow(prompt, image_name, width, height, length, seed, steps,
                        float(inp.get("shift_video", 12)), float(inp.get("shift_audio", 3)),
                        lora=(inp.get("lora") or None), lora_strength=float(inp.get("lora_strength", 1.0)))
    outputs, timings = run_prompt(job, wf)
    videos = [o for o in outputs if o["filename"].lower().endswith((".mp4", ".webm", ".mkv", ".mov"))]
    if not videos:
        return {"error": "no video produced", "outputs": outputs, "log": log_tail(30)}
    v = videos[-1]
    path = os.path.join(COMFY_DIR, v.get("type", "output"), v.get("subfolder", ""), v["filename"])
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    os.remove(path)
    if image_name:
        try:
            os.remove(f"{COMFY_DIR}/input/{image_name}")
        except OSError:
            pass
    if len(data) > MAX_OUTPUT_B64:
        return {"error": f"video too large to return ({len(data)//1048576} MB base64); lower resolution or length"}
    return {"video": data, "mime": "video/mp4", "seed": seed, "width": width, "height": height,
            "frames": length, "seconds_taken": round(time.time() - t0, 1), "comfy_start": t_comfy,
            "timings": timings, "loras": list_loras()}


runpod.serverless.start({"handler": handler})
