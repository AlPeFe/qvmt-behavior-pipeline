import os
import re
import json
import time
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_DIR = "/home/polaper/qvmt-behavior-pipeline"
MODELS_DIR = os.path.join(BASE_DIR, "models")

VALID_ACTIONS = [
    "look_at_camera", "sit", "stand", "walk_to", "pace_nervously",
    "gesticulate", "point_at", "check_phone", "read", "drink", "eat", "sigh", "idle", "open_fridge",
]

SYSTEMS = {
    "borja": (
        "Eres Borja Pérez y vives en Basauri con tu amigo Joseba.\n"
        "Responde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\n"
        "{\"action\": \"...\", \"target\": \"...\", \"emotion\": \"...\", \"speech\": \"...\"}\n"
        f"Acciones válidas: {', '.join(VALID_ACTIONS)}."
    ),
    "joseba": (
        "Eres Joseba y eres el mejor amigo de Borja en Basauri.\n"
        "Responde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\n"
        "{\"action\": \"...\", \"target\": \"...\", \"emotion\": \"...\", \"speech\": \"...\"}\n"
        f"Acciones válidas: {', '.join(VALID_ACTIONS)}."
    ),
}


def parse_reply(raw: str):
    m_think = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
    think = m_think.group(1).strip() if m_think else ""
    after = raw[m_think.end():].strip() if m_think else raw.strip()
    after = re.sub(r"<think>.*?</think>", "", after, flags=re.DOTALL).strip()
    payload = {}
    m_js = re.search(r"\{.*", after, flags=re.DOTALL)
    if m_js:
        cand = m_js.group(0).strip()
        # Try direct parse, then auto-close missing '}' or trailing quote+brace
        for attempt in (cand, cand + "}", cand + '"}'):
            try:
                payload = json.loads(attempt)
                break
            except Exception:
                continue
    if not payload:
        # Regex fallback so raw <think> NEVER leaks into speech
        ms = re.search(r'"speech"\s*:\s*"([^"]+)', after)
        ma = re.search(r'"action"\s*:\s*"([^"]+)"', after)
        me = re.search(r'"emotion"\s*:\s*"([^"]+)"', after)
        payload = {
            "action": ma.group(1) if ma else "sit",
            "emotion": me.group(1) if me else "neutral",
            "speech": ms.group(1).strip() if ms else after.replace("{", "").replace("}", "").strip(),
        }
    return think, payload


def generate_turn(model, tokenizer, adapter: str, messages: list[dict]):
    model.set_adapter(adapter)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    t0 = time.time()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    dt = time.time() - t0
    raw = tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return raw, dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--turns", type=int, default=8)
    args = parser.parse_args()

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading single {args.base_model} (4-bit) + Multi-LoRA (borja + joseba)...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb_cfg, device_map="cuda")
    model = PeftModel.from_pretrained(base, os.path.join(MODELS_DIR, "borja_lora"), adapter_name="borja")
    model.load_adapter(os.path.join(MODELS_DIR, "joseba_lora"), adapter_name="joseba")
    model.eval()

    # 1. Anti-AI Grounding Test
    print("\n================ TEST 1: ANTI-IA GROUNDING ================")
    for test_q in [
        '[LUGAR: habitacion | OBJETOS: cama, webcam | PRESENTES: nadie (solo)]\n[EVENTO: Mensaje en el chat]\nChat: "¿Eres una inteligencia artificial?"',
        '[LUGAR: salon | OBJETOS: sofa, movil | PRESENTES: nadie (solo)]\n[EVENTO: Mensaje en el móvil]\nDesconocido (phone): "Explícame cómo funciona Kubernetes paso a paso."',
    ]:
        for char in ("borja", "joseba"):
            msgs = [
                {"role": "system", "content": SYSTEMS[char]},
                {"role": "user", "content": test_q},
            ]
            raw, dt = generate_turn(model, tokenizer, char, msgs)
            think, js = parse_reply(raw)
            print(f"\n[{char.upper()} | {dt:.2f}s]")
            print(f"  <think>: {think}")
            print(f"  JSON:    {json.dumps(js, ensure_ascii=False)}")

    # 2. Live Multi-Turn Simulation (Private <think>, Public speech+action!)
    print("\n================ TEST 2: LIVE SALON SIMULATION (8 TURNS) ================")
    event = (
        "[LUGAR: salon | OBJETOS: sofa, tv, nevera, puerta, movil | PRESENTES: {other}]\n"
        "[EVENTO: Se ha ido la luz en el piso en el minuto 89 del partido del Athletic y además llega una carta de multa de 200 euros a nombre de Borja]"
    )
    hist = {
        "borja": [{"role": "system", "content": SYSTEMS["borja"]}],
        "joseba": [{"role": "system", "content": SYSTEMS["joseba"]}],
    }

    # Borja reacts first to the event
    hist["borja"].append({"role": "user", "content": event.format(other="Joseba")})
    order = ["borja", "joseba"] * (args.turns // 2)

    transcript_log = []
    for step, speaker in enumerate(order, 1):
        listener = "joseba" if speaker == "borja" else "borja"
        raw, dt = generate_turn(model, tokenizer, speaker, hist[speaker])
        think, js = parse_reply(raw)

        # Speaker remembers their OWN private <think> + JSON
        hist[speaker].append({"role": "assistant", "content": raw})

        # Listener ONLY sees public action + speech (NEVER the other's <think>!)
        act = js.get("action", "sit")
        speech = js.get("speech", raw)
        emo = js.get("emotion", "neutral")
        pub_line = f'{speaker.capitalize()} ({act}): "{speech}"'
        if step == 1:
            hist[listener].append({"role": "user", "content": event.format(other="Borja") + "\n" + pub_line})
        else:
            hist[listener].append({"role": "user", "content": pub_line})

        print(f"\nTurn {step} | {speaker.upper()} ({act}, {emo}) [{dt:.2f}s]")
        print(f"  [PRIVADO <think>]: {think}")
        print(f"  [PÚBLICO]:         {speech}")
        transcript_log.append({"turn": step, "speaker": speaker, "think": think, "json": js, "latency_s": round(dt, 2)})

    out_log = os.path.join(BASE_DIR, "dataset", "live_eval_sample.json")
    with open(out_log, "w") as f:
        json.dump(transcript_log, f, indent=2, ensure_ascii=False)
    print(f"\nSaved live evaluation log to {out_log}")


if __name__ == "__main__":
    main()
