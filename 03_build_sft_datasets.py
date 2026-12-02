import os
import re
import json
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

WORK_DIR = "/home/polaper/qvmt-behavior-pipeline/work"
OUT_DIR = "/home/polaper/qvmt-behavior-pipeline/dataset"
os.makedirs(OUT_DIR, exist_ok=True)

ANNOTATED_PATH = os.path.join(WORK_DIR, "transcripts_visual.json")
EMB_PATH = os.path.join(WORK_DIR, "speaker_embeddings.npz")

LLM_MODEL = "Qwen/Qwen3-8B"

VALID_ACTIONS = [
    "look_at_camera", "sit", "stand", "walk_to", "pace_nervously",
    "gesticulate", "point_at", "check_phone", "read", "drink", "eat", "sigh", "idle",
]
VALID_EMOTIONS = [
    "neutral", "defensive", "annoyed", "smug", "deadpan",
    "tired", "nervous", "excited", "confused", "happy",
]

OBJ_NORMALIZE = {
    "bottle": "botella",
    "table": "mesa",
    "television": "tv",
    "phone": "movil",
    "teléfono móvil": "movil",
    "teléfono": "movil",
    "couch": "sofa",
    "bed": "cama",
    "candles": "velas",
    "newspaper": "periodico",
}

BORJA_SYSTEM = (
    "Eres Borja Pérez y vives en Basauri con tu amigo Joseba.\n"
    "Responde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\n"
    "{\"action\": \"...\", \"target\": \"...\", \"emotion\": \"...\", \"speech\": \"...\"}\n"
    f"Acciones válidas: {', '.join(VALID_ACTIONS)}."
)

JOSEBA_SYSTEM = (
    "Eres Joseba y eres el mejor amigo de Borja en Basauri.\n"
    "Responde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\n"
    "{\"action\": \"...\", \"target\": \"...\", \"emotion\": \"...\", \"speech\": \"...\"}\n"
    f"Acciones válidas: {', '.join(VALID_ACTIONS)}."
)

SCENE_PROMPT_SYSTEM = """Eres un anotador experto de diálogos reales de la serie española 'Qué vida más triste' (Basauri).

PERSONAJES:
- Borja: protagonista egocéntrico, dramático, impulsivo, presume de chorradas, se inventa excusas absurdas para no admitir que la ha cagado, habla a su webcam en su habitación o discute con Joseba. Suele llamar 'Joseba', 'Verónica', 'aita/papá'.
- Joseba: su mejor amigo, pragmático, irónico, seco, le suelta zascas cortos y baja a Borja a la tierra. Suele llamar 'Borja'.
- Veronica: chica con la que intenta ligar Borja (suele llamar 'Borja').
- Padre: el padre de Borja.
- Otro: cualquier otro personaje.

REGLAS ESTRICTAS:
1. NO inventes diálogos nuevos. Conserva el texto REAL de las intervenciones (solo corrige erratas obvias de transcripción como "yo se va" -> "Joseba", y si en una línea hablan dos personajes seguidos sin pausa, sepáralos en dos turnos).
2. Usa las pistas de [VOZ], [EN_PANTALLA] y los vocativos ("Borja", "Joseba") para asignar el hablante exacto. Si alguien lee un SMS en voz alta de Verónica estando con Joseba, suele ser Borja leyendo su móvil.
3. "think" (SOLO para Borja y Joseba; "" para el resto):
   - Escribe 1 frase corta, afilada y específica de ESA réplica en 1ª persona y español coloquial.
   - PROHIBIDO repetir el mismo "think" en dos turnos distintos ni escribir frases genéricas como "Estoy intentando entender" o "No entiendo por qué".
   - Ejemplos buenos de Borja:
     * "Con este mensajito la tengo en el bote, soy un crack."
     * "Me está dejando en ridículo, mejor me hago el ofendido y le doy la vuelta."
     * "Vaya marrón lo del calendario, como me vean en pelotas me hundo."
   - Ejemplos buenos de Joseba:
     * "Menuda película se está montando otra vez, le corto en seco."
     * "No se lo cree ni él, pero paso de discutir veinte minutos."
     * "Qué cutre es, si le digo la verdad se va a picar igual."
4. "emotion": INFIÉRELA DEL TONO REAL DEL DIÁLOGO (NO copies 'neutral' por defecto!). Usa:
   - "smug" (chulo/presumiendo), "defensive" (excusándose), "annoyed" (picado/cabreado), "deadpan" (zasca seco de Joseba), "tired" (resignado), "nervous" (pillado/agobiado), "excited" (venido arriba), "confused" (descolocado), "happy" (contento), "neutral" (solo si realmente no hay carga emocional).
5. "action" debe ser una de: ["look_at_camera","sit","stand","walk_to","pace_nervously","gesticulate","point_at","check_phone","read","drink","eat","sigh","idle"] (elígela acorde al diálogo y gesto, no pongas siempre "sit").
6. Devuelve SOLO un array JSON válido:
[{"speaker":"Borja","think":"...","action":"...","target":"...","emotion":"...","speech":"..."}]
Sin markdown ni texto fuera del JSON."""


def normalize_objects(objs, loc):
    out = []
    for o in objs:
        k = OBJ_NORMALIZE.get(o.lower().strip(), o.lower().strip())
        # Filter obvious VLM hallucinations (bed in salon, sofa in small bedroom)
        if loc == "salon" and k == "cama":
            continue
        if k and k not in out:
            out.append(k)
    return out[:4]


def compute_refined_voice_hints(segs, embs):
    # Identify female/Veronica cluster dynamically: cluster with highest fraction of frames showing Veronica
    clusters = sorted({s["cluster"] for s in segs if s["cluster"] != "SPEAKER_OTHER"})
    veronica_cluster = None
    best_v_rate = 0.0
    for cl in clusters:
        c_segs = [s for s in segs if s["cluster"] == cl]
        if len(c_segs) < 10:
            continue
        v_rate = sum("Veronica" in s["visual"]["characters"] and "Joseba" not in s["visual"]["characters"] for s in c_segs) / len(c_segs)
        b_mentions = sum("borja" in s["text"].lower() for s in c_segs) / len(c_segs)
        score = v_rate + 0.5 * b_mentions
        if v_rate > 0.35 and score > best_v_rate:
            best_v_rate = score
            veronica_cluster = cl

    borja_idx = [
        i for i, s in enumerate(segs)
        if (s["end"] - s["start"]) >= 1.0 and s["cluster"] != veronica_cluster and (
            (s["visual"]["location"] == "habitacion" and s["visual"]["characters"] == ["Borja"])
            or ("joseba" in s["text"].lower() and "borja" not in s["text"].lower())
        )
    ]
    joseba_idx = [
        i for i, s in enumerate(segs)
        if 0.8 <= (s["end"] - s["start"]) <= 5.0
        and s["cluster"] != veronica_cluster
        and s["visual"]["location"] != "habitacion"
        and "borja" in s["text"].lower()
        and "joseba" not in s["text"].lower()
    ]
    fem_idx = [
        i for i, s in enumerate(segs)
        if veronica_cluster is not None
        and (s["end"] - s["start"]) >= 1.0
        and s["cluster"] == veronica_cluster
        and s.get("speaker_sim", 0) >= 0.80
    ]

    print(f"Refined voice anchors: Borja={len(borja_idx)}, Joseba={len(joseba_idx)}, Veronica={len(fem_idx)} (cluster={veronica_cluster})", flush=True)
    c_b = embs[borja_idx].mean(0) if borja_idx else np.zeros(embs.shape[1], dtype=np.float32)
    c_b /= (np.linalg.norm(c_b) + 1e-8)
    c_j = embs[joseba_idx].mean(0) if joseba_idx else np.zeros(embs.shape[1], dtype=np.float32)
    c_j /= (np.linalg.norm(c_j) + 1e-8)
    c_v = embs[fem_idx].mean(0) if fem_idx else np.zeros(embs.shape[1], dtype=np.float32)
    c_v /= (np.linalg.norm(c_v) + 1e-8)

    for i, s in enumerate(segs):
        sb = float(embs[i] @ c_b)
        sj = float(embs[i] @ c_j)
        sv = float(embs[i] @ c_v) if fem_idx else 0.0
        diff = sj - sb
        if veronica_cluster is not None and s["cluster"] == veronica_cluster and sv >= 0.78:
            hint = "Veronica"
        elif s["visual"]["location"] == "habitacion" and s["visual"]["characters"] == ["Borja"]:
            hint = "Borja (solo webcam)"
        elif joseba_idx and diff >= 0.025:
            hint = f"Joseba (+{diff:.2f})"
        elif joseba_idx and diff <= -0.015:
            hint = f"Borja (+{-diff:.2f})"
        else:
            hint = "Borja/Joseba?"
        s["voice_hint"] = hint


def group_into_scenes(segs, max_gap=4.5, max_utts=10):
    scenes = []
    cur = []
    for s in segs:
        if not cur:
            cur.append(s)
            continue
        prev = cur[-1]
        gap = s["start"] - prev["end"]
        loc_changed = s["visual"]["location"] != prev["visual"]["location"]
        vid_changed = s["video"] != prev["video"]
        if vid_changed or gap > max_gap or loc_changed or len(cur) >= max_utts:
            scenes.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur:
        scenes.append(cur)
    return scenes


def parse_turns_json(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        arr = json.loads(raw)
        if not isinstance(arr, list):
            return []
    except Exception:
        return []
    cleaned = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        spk = str(item.get("speaker", "Otro")).strip()
        if spk not in {"Borja", "Joseba", "Veronica", "Padre", "Otro"}:
            spk = "Otro"
        speech = str(item.get("speech", "")).strip()
        if not speech:
            continue
        think = re.sub(r"\s+", " ", str(item.get("think", "")).strip())
        act = str(item.get("action", "sit")).strip()
        if act not in VALID_ACTIONS:
            act = "sit"
        target = str(item.get("target", "room")).strip().lower() or "room"
        emo = str(item.get("emotion", "neutral")).strip()
        if emo not in VALID_EMOTIONS:
            emo = "neutral"
        cleaned.append({
            "speaker": spk,
            "think": think,
            "action": act,
            "target": target,
            "emotion": emo,
            "speech": speech,
        })
    return cleaned


def merge_thinks(t1: str, t2: str) -> str:
    t1 = t1.strip()
    t2 = t2.strip()
    if not t1:
        return t2
    if not t2:
        return t1
    # Deduplicate identical or substring thinks
    if t2.lower() in t1.lower():
        return t1
    if t1.lower() in t2.lower():
        return t2
    # Keep concise (max ~220 chars)
    if len(t1) + len(t2) > 220:
        return t2 if len(t2) >= len(t1) else t1
    sep = " " if t1.endswith((".", "!", "?")) else ". "
    return t1 + sep + t2


def build_character_example(scene_meta: dict, turns: list[dict], target_char: str, system_prompt: str):
    merged = []
    for t in turns:
        if merged and merged[-1]["speaker"] == t["speaker"]:
            merged[-1]["speech"] = (merged[-1]["speech"] + " " + t["speech"]).strip()
            merged[-1]["think"] = merge_thinks(merged[-1]["think"], t["think"])
            # Prefer non-neutral emotion & non-sit action when merging
            if merged[-1]["emotion"] == "neutral" and t["emotion"] != "neutral":
                merged[-1]["emotion"] = t["emotion"]
            if merged[-1]["action"] == "sit" and t["action"] != "sit":
                merged[-1]["action"] = t["action"]
                merged[-1]["target"] = t["target"]
        else:
            merged.append(dict(t))

    if not any(t["speaker"] == target_char for t in merged):
        return None

    loc = scene_meta["location"]
    objs = ", ".join(scene_meta["objects"]) if scene_meta["objects"] else "sofa, mesa"
    present = [c for c in scene_meta["characters"] if c != target_char]
    present_str = ", ".join(present) if present else "nadie (solo)"
    header = f"[LUGAR: {loc} | OBJETOS: {objs} | PRESENTES: {present_str}]"

    messages = [{"role": "system", "content": system_prompt}]
    pending_user_lines = [header]

    for t in merged:
        if t["speaker"] == target_char:
            if not pending_user_lines:
                pending_user_lines.append("[CONTINUA LA ESCENA]")
            messages.append({"role": "user", "content": "\n".join(pending_user_lines)})
            pending_user_lines = []

            think = t["think"] or "A ver cómo salgo de esta."
            payload = json.dumps(
                {
                    "action": t["action"],
                    "target": t["target"],
                    "emotion": t["emotion"],
                    "speech": t["speech"],
                },
                ensure_ascii=False,
            )
            messages.append({"role": "assistant", "content": f"<think>{think}</think>\n{payload}"})
        else:
            pending_user_lines.append(f"{t['speaker']} ({t['action']}): \"{t['speech']}\"")

    if len(messages) < 3 or messages[-1]["role"] != "assistant":
        return None
    return {"messages": messages, "meta": scene_meta}


def main():
    torch.manual_seed(42)
    with open(ANNOTATED_PATH) as f:
        segs = json.load(f)
    embs = np.load(EMB_PATH)["embeddings"]

    compute_refined_voice_hints(segs, embs)
    scenes = group_into_scenes(segs)
    print(f"Grouped {len(segs)} utterances into {len(scenes)} visual/temporal scenes", flush=True)

    print(f"Loading {LLM_MODEL} in 4-bit NF4 on CUDA...", flush=True)
    t0 = time.time()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        quantization_config=bnb_cfg,
        device_map="cuda",
    )
    model.eval()
    print(f"Loaded {LLM_MODEL} in {time.time() - t0:.1f}s", flush=True)

    annotated_scenes = []
    borja_sft = []
    joseba_sft = []
    speaker_totals = {}
    emotion_totals = {}
    action_totals = {}

    t_run = time.time()
    for s_idx, sc in enumerate(scenes, 1):
        loc = sc[0]["visual"]["location"]
        all_chars = []
        raw_objs = []
        for u in sc:
            for c in u["visual"]["characters"]:
                if c not in all_chars:
                    all_chars.append(c)
            raw_objs.extend(u["visual"]["objects"])
        all_objs = normalize_objects(raw_objs, loc)

        lines = []
        for u in sc:
            lines.append(
                f"[{u['start']:.1f}s | VOZ:{u['voice_hint']} | EN_PANTALLA:{','.join(u['visual']['characters']) or '?'} "
                f"| GESTO_VLM:{u['visual']['action']}] {u['text']}"
            )
        user_msg = (
            f"ESCENA #{s_idx} (Lugar: {loc} | Objetos: {', '.join(all_objs) or 'ninguno'})\n"
            + "\n".join(lines)
            + "\n\nDevuelve el array JSON con hablantes, thinks únicos y afilados, emociones reales del diálogo y acciones."
        )

        msgs = [
            {"role": "system", "content": SCENE_PROMPT_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=1500,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                repetition_penalty=1.12,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        turns = parse_turns_json(gen)

        scene_meta = {
            "scene_id": s_idx,
            "video": sc[0]["video"],
            "start": sc[0]["start"],
            "end": sc[-1]["end"],
            "location": loc,
            "characters": all_chars,
            "objects": all_objs,
        }
        for t in turns:
            speaker_totals[t["speaker"]] = speaker_totals.get(t["speaker"], 0) + 1
            emotion_totals[t["emotion"]] = emotion_totals.get(t["emotion"], 0) + 1
            action_totals[t["action"]] = action_totals.get(t["action"], 0) + 1

        annotated_scenes.append({"meta": scene_meta, "turns": turns})

        ex_b = build_character_example(scene_meta, turns, "Borja", BORJA_SYSTEM)
        if ex_b:
            borja_sft.append(ex_b)
        ex_j = build_character_example(scene_meta, turns, "Joseba", JOSEBA_SYSTEM)
        if ex_j:
            joseba_sft.append(ex_j)

        if s_idx % 15 == 0 or s_idx == len(scenes):
            elapsed = time.time() - t_run
            print(f"  Scene {s_idx:3d}/{len(scenes)} ({elapsed:.1f}s) | turns={len(turns)} | borja_ex={len(borja_sft)} joseba_ex={len(joseba_sft)}", flush=True)

    scenes_out = os.path.join(OUT_DIR, "scenes_annotated.json")
    borja_out = os.path.join(OUT_DIR, "borja_sft.jsonl")
    joseba_out = os.path.join(OUT_DIR, "joseba_sft.jsonl")

    with open(scenes_out, "w") as f:
        json.dump(annotated_scenes, f, indent=2, ensure_ascii=False)
    with open(borja_out, "w") as f:
        for ex in borja_sft:
            f.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")
    with open(joseba_out, "w") as f:
        for ex in joseba_sft:
            f.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")

    for name, path in [("borja_sft", borja_out), ("joseba_sft", joseba_out)]:
        n_rows = 0
        n_asst = 0
        for line in open(path):
            row = json.loads(line)
            n_rows += 1
            for m in row["messages"]:
                if m["role"] == "user":
                    assert "<think>" not in m["content"], f"Leaked think in user turn of {name}!"
                elif m["role"] == "assistant":
                    n_asst += 1
                    assert m["content"].startswith("<think>") and "</think>\n" in m["content"]
                    js = m["content"].split("</think>\n", 1)[1]
                    parsed = json.loads(js)
                    assert all(k in parsed for k in ("action", "target", "emotion", "speech"))
        print(f"VALIDATED {name}: {n_rows} multi-turn scenes, {n_asst} assistant turns (100% valid JSON, 0 leaked think)")

    print("\nSpeakers:", speaker_totals, flush=True)
    print("Emotions:", emotion_totals, flush=True)
    print("Actions:", action_totals, flush=True)


if __name__ == "__main__":
    main()
