import os
import re
import json
import copy

DATASET_DIR = "/home/polaper/qvmt-behavior-pipeline/dataset"

THIRD_PERSON_THINK_PATTERNS = [
    r"^\s*(?:se da cuenta|lo pilla|le hace ver|sigue con su|sigue sin|le da tiempo|lo mira|ella |él |borja |joseba )",
    r"follando con su madre",
]


def is_bad_assistant_turn(content: str, self_name: str, other_name: str) -> tuple[bool, str]:
    if "</think>\n" not in content or not content.startswith("<think>"):
        return True, "bad_format"
    think_part, js_part = content.split("</think>\n", 1)
    think = think_part[len("<think>"):].strip()
    try:
        js = json.loads(js_part)
    except Exception:
        return True, "bad_json"

    speech = str(js.get("speech", "")).strip()
    if not speech:
        return True, "empty_speech"

    # 1. Leaked metadata markers
    if any(tok in speech for tok in ("Borja/Joseba", "VOZ:", "EN_PANTALLA:", "GESTO_VLM:")):
        return True, "leaked_meta"

    # 2. Unsplit multi-speaker run-on blobs
    low = speech.lower()
    if len(speech) > 220:
        return True, "too_long_blob"
    if "borja" in low and "joseba" in low and "borja pérez" not in low and "borja perez" not in low:
        return True, "both_names_blob"

    # 3. Calling the listener by own name (self-vocative diarization leak)
    self_low = self_name.lower()
    # Allow Borja's famous 3rd-person self-bragging ("Borja Pérez") or "soy Borja"
    cleaned = re.sub(r"\b(?:soy|me llamo|siempre estar[aá])\s+" + self_low + r"(?:\s+p[eé]rez)?\b", "", low)
    if self_low == "borja":
        cleaned = re.sub(r"\bborja\s+p[eé]rez\b", "", cleaned)
    if re.search(r"\b" + self_low + r"\b", cleaned):
        return True, "self_vocative"

    # 4. 3rd-person narrator think or corrupted think
    t_low = think.lower()
    for pat in THIRD_PERSON_THINK_PATTERNS:
        if re.search(pat, t_low):
            return True, "third_person_think"

    return False, "ok"


def clean_sft_file(in_path: str, out_path: str, self_name: str, other_name: str):
    rows = [json.loads(l) for l in open(in_path) if l.strip()]
    cleaned_rows = []
    drop_reasons = {}
    kept_turns = 0
    dropped_turns = 0

    for r in rows:
        msgs = r["messages"]
        sys_msg = msgs[0]
        # Walk pairs of (user, assistant); truncate scene at first contaminated assistant turn
        # to keep multi-turn coherence 100% intact!
        new_msgs = [sys_msg]
        i = 1
        while i + 1 < len(msgs):
            u_m, a_m = msgs[i], msgs[i + 1]
            if u_m["role"] != "user" or a_m["role"] != "assistant":
                break
            # Also drop leaked meta in user turn
            if "Borja/Joseba?" in u_m["content"] or "<think>" in u_m["content"]:
                break
            bad, reason = is_bad_assistant_turn(a_m["content"], self_name, other_name)
            if bad:
                dropped_turns += 1
                drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
                break
            new_msgs.append(u_m)
            new_msgs.append(a_m)
            kept_turns += 1
            i += 2

        if len(new_msgs) >= 3:
            cleaned_rows.append({"messages": new_msgs})

    with open(out_path, "w") as f:
        for r in cleaned_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"CLEANED SFT {self_name}: {len(rows)} -> {len(cleaned_rows)} scenes | kept_turns={kept_turns}, dropped_turns={dropped_turns} | reasons={drop_reasons}")
    return cleaned_rows


def clean_and_augment_dpo(in_path: str, out_path: str, clean_sft_rows: list, self_name: str, other_name: str):
    rows = [json.loads(l) for l in open(in_path) if l.strip()]
    kept = []
    dropped = 0
    for r in rows:
        chosen_c = r["chosen"][0]["content"]
        bad, _ = is_bad_assistant_turn(chosen_c, self_name, other_name)
        if bad:
            dropped += 1
            continue
        # Ensure prompt has no leaked meta
        if any("Borja/Joseba?" in m["content"] for m in r["prompt"]):
            dropped += 1
            continue
        kept.append(r)

    # Add up to 35 explicit anti-self-name-confusion DPO pairs directly from clean real scenes
    # where the character addresses the OTHER character by name!
    # chosen: original clean turn calling other_name
    # rejected: identical turn but with other_name swapped to self_name (teaches DPO NEVER to call the other by own name!)
    added_name_pairs = 0
    pat_other = re.compile(r"\b" + re.escape(other_name) + r"\b")
    for r in clean_sft_rows:
        if added_name_pairs >= 35:
            break
        msgs = r["messages"]
        for i in range(2, len(msgs), 2):
            a_c = msgs[i]["content"]
            think_part, js_part = a_c.split("</think>\n", 1)
            js = json.loads(js_part)
            sp = js["speech"]
            if pat_other.search(sp):
                bad_sp = pat_other.sub(self_name, sp)
                bad_js = dict(js)
                bad_js["speech"] = bad_sp
                bad_c = think_part + "</think>\n" + json.dumps(bad_js, ensure_ascii=False)
                kept.append({
                    "prompt": msgs[:i],
                    "chosen": [{"role": "assistant", "content": a_c}],
                    "rejected": [{"role": "assistant", "content": bad_c}],
                })
                added_name_pairs += 1
                break

    with open(out_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"CLEANED DPO {self_name}: {len(rows)} -> {len(kept)} pairs (dropped={dropped}, added_name_guard={added_name_pairs})")


def main():
    b_sft = clean_sft_file(
        os.path.join(DATASET_DIR, "borja_sft_final.jsonl"),
        os.path.join(DATASET_DIR, "borja_sft_v2.jsonl"),
        "Borja", "Joseba",
    )
    j_sft = clean_sft_file(
        os.path.join(DATASET_DIR, "joseba_sft_final.jsonl"),
        os.path.join(DATASET_DIR, "joseba_sft_v2.jsonl"),
        "Joseba", "Borja",
    )
    clean_and_augment_dpo(
        os.path.join(DATASET_DIR, "borja_dpo.jsonl"),
        os.path.join(DATASET_DIR, "borja_dpo_v2.jsonl"),
        b_sft, "Borja", "Joseba",
    )
    clean_and_augment_dpo(
        os.path.join(DATASET_DIR, "joseba_dpo.jsonl"),
        os.path.join(DATASET_DIR, "joseba_dpo_v2.jsonl"),
        j_sft, "Joseba", "Borja",
    )

    # Promote v2 as the active clean datasets
    for name in ("borja", "joseba"):
        os.replace(os.path.join(DATASET_DIR, f"{name}_sft_v2.jsonl"), os.path.join(DATASET_DIR, f"{name}_sft_final.jsonl"))
        os.replace(os.path.join(DATASET_DIR, f"{name}_dpo_v2.jsonl"), os.path.join(DATASET_DIR, f"{name}_dpo.jsonl"))
    print("Promoted cleaned v2 datasets to *_sft_final.jsonl and *_dpo.jsonl!")


if __name__ == "__main__":
    main()
