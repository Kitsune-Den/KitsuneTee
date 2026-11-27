"""Cat meme prints for the Kitsune tee, painted on Qwen Studio (ComfyUI + Qwen-Image 2.1 at
http://127.0.0.1:8188, or QWEN_STUDIO_URL). Our own generated cat, not a known meme photo.

    py -3.12 tools/gen_print.py                 # every caption
    py -3.12 tools/gen_print.py lives horde     # just these

Raw PNGs and their seed/prompt go to art/prints/.
"""
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "art" / "prints"
COMFY = os.environ.get("QWEN_STUDIO_URL", "http://127.0.0.1:8188")
W, H = 1024, 1024
STEPS = 25

STYLE = (
    "A classic internet cat meme image, square: one funny photograph of a cat filling the whole frame, "
    "sharp and well lit, expressive face. Big bold white Impact-style capital letters with a thick black outline, "
    "one line of caption across the top of the photo and one line across the bottom, perfectly spelled. "
    "No other text, no watermark, no signature, no border. "
)

CAPTIONS = {
    "lives": ("A scruffy orange tabby cat in front of a ruined boarded-up farmhouse, staring at the camera with "
              "a deadpan, unimpressed face.", "NINE LIVES", "SEVEN DAYS"),
    "horde": ("A wide-eyed grey kitten peeking over a wooden barricade at night under a red moon, looking "
              "alarmed.", "I CAN HAZ", "HORDE NIGHT?"),
    "loot": ("A smug black cat sitting inside an open cardboard box full of tin cans and scrap, one paw on a can "
             "of food.", "THIS LOOT", "IS MINE NOW"),
    "screamer": ("A fluffy white cat with its mouth wide open mid-yowl, ears back, very dramatic.",
                 "WHEN THE SCREAMER", "STARTS IT"),
}


def call(path, body=None):
    req = urllib.request.Request(COMFY + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def graph(prompt, seed, prefix):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen-image-2.1-UC-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "5": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["3", 0], "prompt": prompt, "negative_prompt": "", "resolution": 1024}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["5", 1], "latent_image": ["6", 0],
                                                   "seed": seed, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["4", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    }


def render(name):
    scene, top, bottom = CAPTIONS[name]
    prompt = STYLE + scene + f' The top caption reads exactly "{top}". The bottom caption reads exactly "{bottom}".'
    seed = random.randrange(2**31)
    pid = json.loads(call("/prompt", {"prompt": graph(prompt, seed, f"kitsune-tee/{name}")}))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(3)
        hist = json.loads(call(f"/history/{pid}"))
        if pid in hist:
            break
        if time.time() - t0 > 900:
            print(f"{name}: timed out", file=sys.stderr)
            return
    errors = [m[1] for m in hist[pid]["status"]["messages"] if m[0] == "execution_error"]
    if errors:
        print(f"{name}: {errors[0]['node_type']} failed: {errors[0]['exception_message'].strip()}", file=sys.stderr)
        return
    img = hist[pid]["outputs"]["9"]["images"][0]
    q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
    (OUT / f"{name}.png").write_bytes(call(f"/view?{q}"))
    (OUT / f"{name}.json").write_text(json.dumps({"seed": seed, "prompt": prompt}, indent=1))
    print(f"{name}: seed={seed} {time.time() - t0:.0f}s", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(CAPTIONS):
        render(name)


if __name__ == "__main__":
    main()
