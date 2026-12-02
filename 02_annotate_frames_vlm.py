import os
import re
import json
import time
import subprocess
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

WORK_DIR = "/home/polaper/qvmt-behavior-pipeline/work"
FRAMES_DIR = os.path.join(WORK_DIR, "frames")
TRANSCRIPTS_PATH = os.path.join(WORK_DIR, "transcripts.json")
ANNOTATED_PATH = os.path.join(WORK_DIR, "transcripts_visual.json")
os.makedirs(FRAMES_DIR, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

SYSTEM_PROMPT = (
    "You are a concise video scene annotator for a Spanish sitcom ('Qué vida más triste'). "
    "Characters you may see:\n"
    "- Borja: young man with short dark hair, thick eyebrows, usually in t-shirt/hoodie, often sitting on a colorful striped bed facing the webcam or on a patterned sofa.\n"
    "- Joseba: young man, slightly stockier, short brown hair, often in a polo/shirt sitting next to Borja on the sofa.\n"
    "- Veronica: young woman with long dark hair.\n"
    "- Padre: older balding man (50s-60s), often in a plaid shirt or vest.\n"
    "Output ONLY a valid minified JSON object with these exact keys:\n"
    "{\"location\": one of [\"habitacion\",\"salon\",\"comedor\",\"cocina\",\"bar\",\"calle\",\"coche\",\"otro\"], "
    "\"characters\": list of visible character names from [\"Borja\",\"Joseba\",\"Veronica\",\"Padre\",\"Otro\"], "
    "\"objects\": list of 1-4 visible concrete objects in Spanish (e.g. [\"cama\",\"webcam\",\"sofa\",\"velas\",\"periodico\",\"mesa\",\"botella\",\"tv\",\"movil\"]), "
    "\"action\": one of [\"look_at_camera\",\"sit\",\"stand\",\"gesticulate\",\"point_at\",\"check_phone\",\"read\",\"drink\",\"eat\",\"sigh\",\"walk\",\"idle\"], "
    "\"emotion\": one of [\"neutral\",\"defensive\",\"annoyed\",\"smug\",\"deadpan\",\"tired\",\"nervous\",\"excited\",\"confused\",\"happy\"]}\n"
    "Return ONLY raw JSON, no markdown fences."
)

VALID_LOCS = {"habitacion", "salon", "comedor", "cocina", "bar", "calle", "coche", "otro"}
VALID_ACTIONS = {"look_at_camera", "sit", "stand", "gesticulate", "point_at", "check_phone", "read", "drink", "eat", "sigh", "walk", "idle"}
VALID_EMOTIONS = {"neutral", "defensive", "annoyed", "smug", "deadpan", "tired", "nervous", "excited", "confused", "happy"}


def extract_frames_batch(video_path: str, targets: list[tuple[int, float]]):
    """Extract midpoint frames efficiently using ffmpeg."""
    for seg_id, ts in targets:
        out_jpg = os.path.join(FRAMES_DIR, f"seg_{seg_id:05d}.jpg")
        if os.path.exists(out_jpg):
            continue
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, ts):.3f}",
            "-i", video_path,
            "-frames:v", "1", "-q:v", "3",
            out_jpg,
        ]
        subprocess.run(cmd, check=True)


def parse_json_safe(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        d = json.loads(raw)
    except Exception:
        d = {}
    loc = d.get("location", "otro")
    if loc not in VALID_LOCS:
        loc = "otro"
    chars = d.get("characters", [])
    if not isinstance(chars, list):
        chars = []
    chars = [c for c in chars if c in {"Borja", "Joseba", "Veronica", "Padre", "Otro"}]
    objs = d.get("objects", [])
    if not isinstance(objs, list):
        objs = []
    objs = [str(o).strip().lower() for o in objs[:4] if str(o).strip()]
    act = d.get("action", "sit")
    if act not in VALID_ACTIONS:
        act = "sit"
    emo = d.get("emotion", "neutral")
    if emo not in VALID_EMOTIONS:
        emo = "neutral"
    return {
        "location": loc,
        "characters": chars,
        "objects": objs,
        "action": act,
        "emotion": emo,
    }


def main():
    with open(TRANSCRIPTS_PATH) as f:
        segs = json.load(f)

    # Select keyframes to annotate: every utterance >= 1.8s apart (micro-utterances inherit nearest keyframe)
    key_map = {}  # seg_id -> key_seg_id
    keyframes = []  # list of (seg_id, video_path, mid_t)
    last_video = None
    last_t = -999.0
    last_kid = None

    for s in segs:
        mid_t = 0.5 * (s["start"] + s["end"])
        if s["video"] != last_video or (mid_t - last_t) >= 1.8:
            last_video = s["video"]
            last_t = mid_t
            last_kid = s["id"]
            keyframes.append((s["id"], s["video_path"], mid_t))
        key_map[s["id"]] = last_kid

    print(f"Total utterances: {len(segs)} -> {len(keyframes)} visual keyframes to extract & annotate", flush=True)

    # 1. Extract keyframes
    t0 = time.time()
    by_video = {}
    for sid, vp, ts in keyframes:
        by_video.setdefault(vp, []).append((sid, ts))
    for vp, items in by_video.items():
        extract_frames_batch(vp, items)
    print(f"Extracted {len(keyframes)} frames in {time.time() - t0:.1f}s", flush=True)

    # 2. Load Qwen2.5-VL-3B-Instruct (already in HF cache!)
    print(f"Loading {MODEL_ID}...", flush=True)
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(f"Loaded VLM in {time.time() - t_load:.1f}s", flush=True)

    # 3. Annotate keyframes
    visual_cache = {}
    t_vlm = time.time()
    for idx, (sid, _, ts) in enumerate(keyframes, 1):
        img_path = os.path.join(FRAMES_DIR, f"seg_{sid:05d}.jpg")
        img = Image.open(img_path).convert("RGB")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "Annotate location, visible characters, objects, main action, and emotion as JSON."},
                ],
            },
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[img], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        gen = processor.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        ann = parse_json_safe(gen)
        visual_cache[sid] = ann

        if idx % 25 == 0 or idx == len(keyframes):
            elapsed = time.time() - t_vlm
            rate = idx / max(elapsed, 1e-3)
            eta = (len(keyframes) - idx) / max(rate, 1e-3)
            print(f"  [{idx:3d}/{len(keyframes)}] ({rate:.2f} img/s, ETA {eta:.0f}s) seg_{sid:05d} -> {ann}", flush=True)

    # Attach visual annotations to every segment
    loc_counts = {}
    char_counts = {}
    for s in segs:
        ann = visual_cache[key_map[s["id"]]]
        s["visual"] = ann
        loc_counts[ann["location"]] = loc_counts.get(ann["location"], 0) + 1
        for c in ann["characters"]:
            char_counts[c] = char_counts.get(c, 0) + 1

    with open(ANNOTATED_PATH, "w") as f:
        json.dump(segs, f, indent=2, ensure_ascii=False)

    print(f"\nSaved visual annotations for {len(segs)} utterances to {ANNOTATED_PATH}", flush=True)
    print("Locations:", loc_counts, flush=True)
    print("Characters on screen:", char_counts, flush=True)


if __name__ == "__main__":
    main()
