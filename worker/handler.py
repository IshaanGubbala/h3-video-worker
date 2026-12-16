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
  sparse        float optional Spark-Attn keep_percent (e.g. 20; 0/omitted = dense attention), sparse_min_tokens int (default 12288)
  cache         float default 0 (off): EasyCache reuse threshold, e.g. 0.2; skips near-duplicate denoise steps
  list_loras    bool  if true, only return {"loras": [...]}
  warmup        bool  if true, start ComfyUI and run a tiny 1-step clip so models sit in VRAM
  enhance       bool  default false: rewrite the prompt into H3's structured format with a vision LLM on OpenRouter (env OPENROUTER_API_KEY, ENHANCE_MODEL)
  enhance_system str  optional custom rewriter instructions (default: prompts/rewriter.txt, fetched live) ({image_rule}, {seconds} placeholders; JSON output contract appended)
  enhance_model str   optional OpenRouter model id(s), comma separated fallbacks (default env ENHANCE_MODEL)
  enhance_only  bool  return only the rewritten prompt (no video, no ComfyUI)
  client_rewrite dict {model, seconds}: prompt was already rewritten in the browser (reported back only)
  raw_prompt    bool  default false: send the prompt as-is (no enhance, no auto-format)
  workflow      dict  debug: run this ComfyUI API workflow and return its text/file outputs
Env: COMFY_ARGS = extra ComfyUI CLI flags (space separated), e.g. "--fast"
Env: H3_UNET, H3_CLIP, H3_VAE, H3_AUDIO_VAE = model filenames on the volume (required)
Videos too big for one result come back as {"file", "parts", "size"}; fetch each with {"fetch": file, "part": i}.
Output: {"video": <base64 mp4>, "mime": "video/mp4", "seed", "width", "height", "frames", "seconds_taken", "loras"}
"""
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import os
import random
import re
import shutil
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
# Model source: Runpod model cache (HF repo on local NVMe) if configured & present, else the network volume.
HF_CACHE_REPO = os.environ.get("HF_CACHE_REPO", "")
MODEL_ROOT = "/runpod-volume/models"
EXTRA_PATHS = f"{COMFY_DIR}/extra_model_paths.yaml"
MODEL_SOURCE = "network-volume"


def _hf_snapshot(repo):
    base = f"/runpod-volume/huggingface-cache/hub/models--{repo.replace('/', '--')}"
    try:
        ref = open(f"{base}/refs/main").read().strip()
        if os.path.isdir(f"{base}/snapshots/{ref}"):
            return f"{base}/snapshots/{ref}"
        snaps = sorted(os.listdir(f"{base}/snapshots"))
        return f"{base}/snapshots/{snaps[-1]}" if snaps else None
    except OSError:
        return None


if HF_CACHE_REPO:
    _snap = _hf_snapshot(HF_CACHE_REPO)
    if _snap:
        MODEL_ROOT, MODEL_SOURCE = _snap, "model-cache"
        EXTRA_PATHS = "/tmp/extra_model_paths.yaml"
        with open(EXTRA_PATHS, "w") as f:
            f.write(f"cache:\n  base_path: {_snap}\n  diffusion_models: diffusion_models\n"
                    "  text_encoders: text_encoders\n  vae: vae\n  loras: loras\n")
        # Triton kernel cache ships in the repo as a tarball; unpack to local disk.
        tri = os.path.join(_snap, "cache", "triton.tar")
        if os.path.exists(tri):
            os.makedirs("/tmp/triton", exist_ok=True)
            subprocess.run(["tar", "--no-same-owner", "-xf", tri, "-C", "/tmp/triton"], check=False)
            os.environ["TRITON_CACHE_DIR"] = "/tmp/triton"
        elif not os.access("/runpod-volume", os.W_OK):
            os.environ["TRITON_CACHE_DIR"] = "/tmp/triton"
    else:
        print(f"HF_CACHE_REPO={HF_CACHE_REPO} not found in model cache; using network volume", flush=True)

LORA_DIR = os.path.join(MODEL_ROOT, "loras")
# Runpod caps /run results (~10 MB). Bigger videos are saved on the network volume and fetched in parts.
MAX_INLINE_B64 = 9 * 1024 * 1024
PART_BYTES = 6 * 1024 * 1024
BIG_DIR = "/runpod-volume/outputs"
BIG_TTL = 24 * 3600


def save_big(path, job_id):
    """Keep an oversized video on the volume (pruned after BIG_TTL). Returns (file name, part count)."""
    os.makedirs(BIG_DIR, exist_ok=True)
    for f in os.listdir(BIG_DIR):
        old = os.path.join(BIG_DIR, f)
        try:
            if time.time() - os.path.getmtime(old) > BIG_TTL:
                os.remove(old)
        except OSError:
            pass
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(job_id))[:80] + os.path.splitext(path)[1]
    dest = os.path.join(BIG_DIR, name)
    shutil.copyfile(path, dest)
    return name, -(-os.path.getsize(dest) // PART_BYTES)


def read_part(name, part):
    path = os.path.join(BIG_DIR, os.path.basename(str(name)))
    if not os.path.isfile(path):
        return {"error": "saved video not found (kept for 24 h)"}
    with open(path, "rb") as f:
        f.seek(max(0, int(part)) * PART_BYTES)
        return {"data": base64.b64encode(f.read(PART_BYTES)).decode()}


# Prefetch: read model files with big parallel sequential reads so they land in the page cache
# before ComfyUI's mmap page-faults through them (network volume random reads are slow).
PREFETCH = {}


def _prefetch_file(path, workers=8, chunk=64 << 20):
    t = time.time()
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    fd = os.open(path, os.O_RDONLY)
    def read_range(off):
        end = min(off + chunk, size)
        while off < end:
            b = os.pread(fd, min(16 << 20, end - off), off)
            if not b:
                break
            off += len(b)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(read_range, range(0, size, chunk)))
    os.close(fd)
    dt = time.time() - t
    PREFETCH[os.path.basename(path)] = {"gb": round(size / 1e9, 1), "s": round(dt, 1), "mb_s": round(size / 1e6 / max(dt, 1e-3))}


def _prefetch_all():
    if os.environ.get("PREFETCH", "1") == "0":
        return
    # text encoder first: it is needed first
    for sub, name in (("text_encoders", CLIP), ("diffusion_models", UNET), ("vae", VAE_VIDEO), ("vae", VAE_AUDIO)):
        if name:
            _prefetch_file(os.path.join(MODEL_ROOT, sub, name))
    print("prefetch:", PREFETCH, flush=True)


threading.Thread(target=_prefetch_all, daemon=True).start()

_proc = subprocess.Popen(
    ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
     "--disable-auto-launch", "--disable-metadata",
     "--extra-model-paths-config", EXTRA_PATHS]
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


ALIGN_I2V = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."

def _read_bundled_prompt():
    for f in ("/rewriter.txt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompts", "rewriter.txt")):
        try:
            with open(f) as fh:
                return fh.read()
        except OSError:
            pass
    return ""


# Default rewriter instructions: prompts/rewriter.txt. Fetched from the repo at runtime (cached 5 min) so edits
# ship with a git push, no image rebuild; the copy baked into the image is the fallback.
ENHANCE_SYSTEM = _read_bundled_prompt()
ENHANCE_SYSTEM_URL = os.environ.get(
    "ENHANCE_SYSTEM_URL", "https://raw.githubusercontent.com/IshaanGubbala/h3-video-worker/main/prompts/rewriter.txt")
_SYS_CACHE = {"t": 0.0, "text": ""}


def default_enhance_system():
    if _SYS_CACHE["text"] and time.time() - _SYS_CACHE["t"] < 300:
        return _SYS_CACHE["text"]
    if ENHANCE_SYSTEM_URL:
        try:
            r = requests.get(ENHANCE_SYSTEM_URL, timeout=5)
            if r.ok and "{image_rule}" in r.text:
                _SYS_CACHE.update(t=time.time(), text=r.text)
                return r.text
        except requests.RequestException:
            pass
    return _SYS_CACHE["text"] or ENHANCE_SYSTEM


def format_prompt(text, has_image):
    """Wrap a plain prompt into H3's three-field layout (used when enhance is off or fails)."""
    if "integrated_multimodal_description:" in text:
        if has_image and "<Picture 1>" not in text:
            return ALIGN_I2V + "\n\n" + text
        return text
    out = (f"integrated_multimodal_description: [Shot 1] {text}\n\n"
           "overall_soundscape: Natural ambient sound that matches the scene and the action.\n\n"
           "non_diegetic_music: N/A")
    return (ALIGN_I2V + "\n\n" + out) if has_image else out


OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
ENHANCE_MODELS = [m for m in os.environ.get(
    "ENHANCE_MODEL", "qwen/qwen3-vl-235b-a22b-instruct,mistralai/mistral-small-3.2-24b-instruct").split(",") if m]


def _image_data_url(image_name, max_side=768):
    """Downscaled JPEG of the input image so the rewriter can see the first frame."""
    from PIL import Image
    import io
    im = Image.open(f"{COMFY_DIR}/input/{image_name}").convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


ENHANCE_CONTRACT = ('\n\nOutput format (required): reply with ONLY a JSON object with string keys '
                    '"plan" (your private step-by-step reasoning about subjects, positions and physical order; not shown to the video model), '
                    '"description" (starts with "[Shot 1] "), "soundscape" and "music" ("N/A" if none).')


def _desc_ok(desc, user_text):
    """Reject empty / 'N/A' / refusal-style rewrites so the next model (or the raw prompt) is used."""
    body = re.sub(r"^\[Shot \d+\]\s*", "", desc.strip())
    if len(body) < 40 or body.strip(" .").lower() in ("n/a", "na", "none"):
        return False
    low = body.lower()
    if re.search(r"i can.?t|i cannot|i won.?t|i.?m (sorry|not able|unable)|i am (sorry|not able|unable)|unable to|not able to|can.?t (help|assist|produce|write|create)|cannot (help|assist|produce|write|create)|non-explicit|tasteful alternative|against (my|the) (guidelines|polic)", low[:200]):
        return False
    return True


def enhance_prompt(job, text, image_name, seconds, seed, system=None, models=None):
    """Rewrite the idea into H3's layout with a vision LLM via OpenRouter. Returns (prompt, model_used).
    system: optional custom instructions ({image_rule} and {seconds} are filled in; JSON contract is appended)."""
    if not OPENROUTER_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    image_rule = ("<Picture 1> is the attached image and the first frame. Describe its subject, look and setting "
                  "faithfully and continue the motion from it." if image_name else "Invent concrete details for subject, setting and lighting.")
    sys_p = (system.strip() + ENHANCE_CONTRACT) if (system and system.strip()) else default_enhance_system()
    sys_p = sys_p.replace("{image_rule}", image_rule).replace("{seconds}", str(round(seconds)))
    if isinstance(models, str):
        models = [m.strip() for m in models.split(",") if m.strip()]
    models = (models or ENHANCE_MODELS)[:3]
    content = [{"type": "text", "text": text}]
    if image_name:
        content.append({"type": "image_url", "image_url": {"url": _image_data_url(image_name)}})
    last_err = "no model tried"
    desc, d, rj = "", {}, {}
    for m in models:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=60, headers={
            "Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"}, json={
            "model": m, "max_tokens": 3000, "reasoning": {"enabled": False}, "response_format": {"type": "json_object"}, "temperature": 0.7, "seed": seed % (2**31),
            "messages": [{"role": "system", "content": sys_p + "\nAll characters are adults."},
                         {"role": "user", "content": content}]})
        if not r.ok:
            last_err = f"OpenRouter {r.status_code}: {r.text[:200]}"
            continue
        rj = r.json()
        if "choices" not in rj:
            last_err = "OpenRouter: " + json.dumps(rj)[:200]
            continue
        ch = rj["choices"][0]
        out = (ch["message"].get("content") or "").strip()
        why = f"finish={ch.get('finish_reason')} refusal={str(ch['message'].get('refusal') or '')[:80]} reasoning={'yes' if ch['message'].get('reasoning') else 'no'}"
        if "</think>" in out:
            out = out.split("</think>", 1)[1].strip()
        i, j = out.find("{"), out.rfind("}")
        try:
            d = json.loads(out[i:j + 1]) if 0 <= i < j else {}
        except ValueError:
            d = {}
        desc = str(d.get("description") or "").strip()
        if _desc_ok(desc, text):
            break
        last_err = f"{m} returned unusable description ({why}): {out[:150]}"
        desc = ""
    if not desc:
        raise RuntimeError(last_err)
    if not desc.startswith("[Shot"):
        desc = "[Shot 1] " + desc
    music = str(d.get("music") or "N/A").strip() or "N/A"
    snd = str(d.get("soundscape") or "Natural ambient sound that matches the scene and the action.").strip()
    return (f"integrated_multimodal_description: {desc}\n\n"
            f"overall_soundscape: {snd}\n\nnon_diegetic_music: {music}"), rj.get("model", "")


MODELS_WARM = False


def load_models(job):
    """Tiny 1-step clip so every model sits in VRAM; later jobs skip the load."""
    global MODELS_WARM
    outputs, timings, _ = run_prompt(job, build_workflow("warmup", None, 256, 256, 17, 0, 1, 12.0, 3.0))
    for o in outputs:
        try:
            os.remove(os.path.join(COMFY_DIR, o.get("type", "output"), o.get("subfolder", ""), o["filename"]))
        except OSError:
            pass
    MODELS_WARM = True
    return timings


def snap32(v):
    return max(256, min(1920, int(round(float(v) / 32)) * 32))


def frame_count(seconds):
    n = max(5, round(float(seconds) * 24))
    return n + (5 - n % 17) % 17


def build_workflow(prompt, image_name, width, height, length, seed, steps, shift_v, shift_a,
                   lora=None, lora_strength=1.0, cache=0.0, sparse=0.0, sparse_min_tokens=12288):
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
        "16": {"class_type": "SaveVideo", "inputs": {"video": ["15", 0], "filename_prefix": "h3/out_" + uuid.uuid4().hex[:8], "format": "mp4"}},
    }
    if lora:
        wf["17"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": lora, "strength_model": lora_strength}}
        wf["2"]["inputs"]["model"] = ["17", 0]
    if cache and cache > 0:
        # EasyCache: reuse the transformer output on steps where it barely changes
        wf["18"] = {"class_type": "EasyCache", "inputs": {
            "model": ["2", 0], "reuse_threshold": float(cache), "start_percent": 0.15, "end_percent": 0.95, "verbose": False}}
        wf["10"]["inputs"]["model"] = ["18", 0]
        wf["11"]["inputs"]["model"] = ["18", 0]
    if sparse and sparse > 0:
        # Spark-Attn block-sparse attention (ComfyUI >= 0.48): keep `sparse` % of key blocks exact; faster on long/large clips
        src = wf["10"]["inputs"]["model"]
        wf["19"] = {"class_type": "BlockSparseAttention", "inputs": {
            "model": src, "selection": "spark-attn", "selection.keep_percent": float(sparse),
            "start_percent": 0.0, "end_percent": 1.0, "dense_blocks": "", "min_tokens": int(sparse_min_tokens),
            "extra_tokens": 256, "sink_conditioning": "exact_kv_and_rows", "verbose": True}}
        wf["10"]["inputs"]["model"] = ["19", 0]
        wf["11"]["inputs"]["model"] = ["19", 0]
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
    return (find_outputs(hist), {names.get(k, k): v for k, v in timings.items() if v >= 0.05},
            hist.get("outputs", {}))


def list_loras():
    if not os.path.isdir(LORA_DIR):
        return []
    return sorted(f for f in os.listdir(LORA_DIR) if f.endswith(".safetensors"))


def handler(job):
    global MODELS_WARM
    t0 = time.time()
    inp = job.get("input") or {}
    prompt = (inp.get("prompt") or "").strip()
    if inp.get("fetch"):
        return read_part(inp["fetch"], inp.get("part", 0))
    if inp.get("list_loras"):
        return {"loras": list_loras()}
    missing = [k for k, v in (("H3_UNET", UNET), ("H3_CLIP", CLIP), ("H3_VAE", VAE_VIDEO), ("H3_AUDIO_VAE", VAE_AUDIO)) if not v]
    if missing:
        return {"error": "endpoint env vars not set: " + ", ".join(missing)}
    if isinstance(inp.get("workflow"), dict):
        wait_for_comfy()
        files, timings, outs = run_prompt(job, inp["workflow"])
        return {"outputs": outs, "timings": timings, "seconds_taken": round(time.time() - t0, 1)}
    if inp.get("warmup"):
        wait_for_comfy()
        t_comfy = round(time.time() - t0, 1)
        timings = load_models(job)
        return {"warm": True, "comfy_start": t_comfy, "timings": timings, "prefetch": PREFETCH, "model_source": MODEL_SOURCE,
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

    if inp.get("enhance_only"):  # preview the rewrite without generating (no ComfyUI needed)
        runpod.serverless.progress_update(job, {"stage": "writing prompt"})
        image_name = save_input_image(inp["image"]) if inp.get("image") else None
        t1 = time.time()
        try:
            out, model = enhance_prompt(job, prompt, image_name, seconds, seed,
                                        inp.get("enhance_system"), inp.get("enhance_model"))
            return {"prompt_used": format_prompt(out, bool(image_name)), "enhance_model": model,
                    "enhance_seconds": round(time.time() - t1, 1)}
        except Exception as e:
            return {"error": "rewrite failed: " + str(e)[:300]}
        finally:
            if image_name:
                try:
                    os.remove(f"{COMFY_DIR}/input/{image_name}")
                except OSError:
                    pass

    image_name = save_input_image(inp["image"]) if inp.get("image") else None
    prompt_used, enhanced, t_enh, enh_err, enh_model = prompt, False, 0.0, None, ""
    do_enh = not inp.get("raw_prompt") and inp.get("enhance", False)
    enh = {}

    def _rewrite():  # network-bound; runs while ComfyUI boots and models load
        t1 = time.time()
        try:
            enh["out"], enh["model"] = enhance_prompt(job, prompt, image_name, seconds, seed,
                                                      inp.get("enhance_system"), inp.get("enhance_model"))
        except Exception as e:
            print("enhance failed:", e, flush=True)
            enh["err"] = str(e)[:200]
        enh["t"] = round(time.time() - t1, 1)

    th = threading.Thread(target=_rewrite, daemon=True) if do_enh else None
    if th:
        th.start()
    runpod.serverless.progress_update(job, {"stage": "starting ComfyUI"})
    wait_for_comfy()
    t_comfy = round(time.time() - t0, 1)
    if th and th.is_alive() and not MODELS_WARM:
        runpod.serverless.progress_update(job, {"stage": "loading models + writing prompt"})
        load_models(job)
    if th:
        th.join()
        out, enh_model, enh_err, t_enh = enh.get("out", ""), enh.get("model", ""), enh.get("err"), enh.get("t", 0.0)
        if "integrated_multimodal_description:" in out:
            prompt_used, enhanced = out, True
    cr = inp.get("client_rewrite")
    if isinstance(cr, dict):  # the browser already rewrote the prompt while the GPU was starting
        enhanced, enh_model, t_enh = True, str(cr.get("model", ""))[:100], float(cr.get("seconds", 0) or 0)
    if not inp.get("raw_prompt"):
        prompt_used = format_prompt(prompt_used, bool(image_name))
    wf = build_workflow(prompt_used, image_name, width, height, length, seed, steps,
                        float(inp.get("shift_video", 12)), float(inp.get("shift_audio", 3)),
                        lora=(inp.get("lora") or None), lora_strength=float(inp.get("lora_strength", 1.0)),
                        cache=float(inp.get("cache", 0) or 0),
                        sparse=float(inp.get("sparse", 0) or 0), sparse_min_tokens=int(inp.get("sparse_min_tokens", 12288) or 12288))
    outputs, timings, _ = run_prompt(job, wf)
    MODELS_WARM = True
    videos = [o for o in outputs if o["filename"].lower().endswith((".mp4", ".webm", ".mkv", ".mov"))]
    if not videos:
        return {"error": "no video produced", "outputs": outputs, "log": log_tail(30)}
    v = videos[-1]
    path = os.path.join(COMFY_DIR, v.get("type", "output"), v.get("subfolder", ""), v["filename"])
    if os.path.getsize(path) * 4 // 3 > MAX_INLINE_B64:
        name, parts = save_big(path, job.get("id") or uuid.uuid4().hex)
        payload = {"file": name, "parts": parts, "size": os.path.getsize(path)}
    else:
        with open(path, "rb") as f:
            payload = {"video": base64.b64encode(f.read()).decode()}
    os.remove(path)  # only after the video is safely in the payload or on the volume
    if image_name:
        try:
            os.remove(f"{COMFY_DIR}/input/{image_name}")
        except OSError:
            pass
    return {**payload, "mime": "video/mp4", "seed": seed, "width": width, "height": height,
            "frames": length, "seconds_taken": round(time.time() - t0, 1), "comfy_start": t_comfy,
            "prompt_used": prompt_used, "enhanced": enhanced, "enhance_seconds": t_enh, "enhance_error": enh_err, "enhance_model": enh_model,
            "timings": timings, "loras": list_loras()}


runpod.serverless.start({"handler": handler})
