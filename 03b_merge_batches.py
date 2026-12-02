import os
import json
import shutil

OUT_DIR = "/home/polaper/qvmt-behavior-pipeline/dataset"
BATCHES_DIR = os.path.join(OUT_DIR, "batches")


def main():
    # Archive current dataset output as next batch (batch_02, batch_03, ...)
    os.makedirs(BATCHES_DIR, exist_ok=True)
    existing = sorted([d for d in os.listdir(BATCHES_DIR) if d.startswith("batch_")])
    next_num = len(existing) + 1
    new_batch_dir = os.path.join(BATCHES_DIR, f"batch_{next_num:02d}")
    os.makedirs(new_batch_dir, exist_ok=True)

    for fname in ("borja_sft.jsonl", "joseba_sft.jsonl", "scenes_annotated.json"):
        src = os.path.join(OUT_DIR, fname)
        shutil.copy2(src, os.path.join(new_batch_dir, fname))
    print(f"Archived latest run to {new_batch_dir}")

    # Merge all batches in order
    all_batches = sorted([d for d in os.listdir(BATCHES_DIR) if d.startswith("batch_")])
    borja_rows = []
    joseba_rows = []
    scenes_all = []

    for b in all_batches:
        bdir = os.path.join(BATCHES_DIR, b)
        with open(os.path.join(bdir, "borja_sft.jsonl")) as f:
            b_r = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(bdir, "joseba_sft.jsonl")) as f:
            j_r = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(bdir, "scenes_annotated.json")) as f:
            sc_r = json.load(f)
        for sc in sc_r:
            sc["meta"]["batch"] = b
        borja_rows.extend(b_r)
        joseba_rows.extend(j_r)
        scenes_all.extend(sc_r)
        print(f"  {b}: borja={len(b_r)} scenes, joseba={len(j_r)} scenes, total_scenes={len(sc_r)}")

    # Write merged master files
    for fname, rows in [("borja_sft.jsonl", borja_rows), ("joseba_sft.jsonl", joseba_rows)]:
        out_p = os.path.join(OUT_DIR, fname)
        with open(out_p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(OUT_DIR, "scenes_annotated.json"), "w") as f:
        json.dump(scenes_all, f, indent=2, ensure_ascii=False)

    # Strict validation on merged master datasets
    for name in ("borja_sft.jsonl", "joseba_sft.jsonl"):
        path = os.path.join(OUT_DIR, name)
        n_scenes = 0
        n_turns = 0
        for line in open(path):
            row = json.loads(line)
            n_scenes += 1
            for m in row["messages"]:
                if m["role"] == "user":
                    assert "<think>" not in m["content"], f"Leaked think in {name}!"
                elif m["role"] == "assistant":
                    n_turns += 1
                    assert m["content"].startswith("<think>") and "</think>\n" in m["content"]
                    parsed = json.loads(m["content"].split("</think>\n", 1)[1])
                    assert all(k in parsed for k in ("action", "target", "emotion", "speech"))
        print(f"MERGED & VALIDATED {name}: {n_scenes} scenes, {n_turns} assistant turns (100% valid JSON, 0 leaked think)")


if __name__ == "__main__":
    main()
