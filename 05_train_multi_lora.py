import os
import gc
import json
import time
import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from trl import DPOConfig, DPOTrainer

BASE_DIR = "/home/polaper/qvmt-behavior-pipeline"
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_LEN = 1024


def load_4bit_base(model_id: str):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="cuda",
    )
    model.config.use_cache = False
    return model


def build_sft_dataset(jsonl_path: str, tokenizer, max_len: int = MAX_LEN):
    """Tokenize multi-turn conversations with loss computed STRICTLY on assistant turns (-100 elsewhere)."""
    rows = [json.loads(line) for line in open(jsonl_path) if line.strip()]
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    hdr_len = len(asst_header_ids)

    features = []
    skipped = 0
    for r in rows:
        text = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > max_len:
            ids = ids[:max_len]

        labels = [-100] * len(ids)
        i = 0
        has_label = False
        while i < len(ids) - hdr_len:
            if ids[i : i + hdr_len] == asst_header_ids:
                j = i + hdr_len
                while j < len(ids):
                    labels[j] = ids[j]
                    has_label = True
                    if ids[j] == im_end_id:
                        # Include trailing newline if present
                        if j + 1 < len(ids):
                            labels[j + 1] = ids[j + 1]
                        j += 1
                        break
                    j += 1
                i = j
            else:
                i += 1

        if not has_label:
            skipped += 1
            continue
        features.append({
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": labels,
        })

    print(f"  Built SFT dataset from {os.path.basename(jsonl_path)}: {len(features)} examples (skipped={skipped})", flush=True)
    return Dataset.from_list(features)


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_id] * pad)
            attn_mask.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def train_character(char_name: str, base_model_id: str, sft_epochs: int = 3, dpo_epochs: int = 1):
    t_start = time.time()
    sft_path = os.path.join(DATASET_DIR, f"{char_name}_sft_final.jsonl")
    dpo_path = os.path.join(DATASET_DIR, f"{char_name}_dpo.jsonl")
    sft_out = os.path.join(MODELS_DIR, f"{char_name}_sft_lora")
    final_out = os.path.join(MODELS_DIR, f"{char_name}_lora")

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ================= STAGE 1: QLoRA SFT =================
    print(f"\n================ [{char_name.upper()}] STAGE 1: SFT ({base_model_id}) ================", flush=True)
    sft_ds = build_sft_dataset(sft_path, tokenizer, max_len=MAX_LEN)

    model = load_4bit_base(base_model_id)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    sft_args = TrainingArguments(
        output_dir=os.path.join(MODELS_DIR, f"_tmp_{char_name}_sft"),
        num_train_epochs=sft_epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2.0e-4,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=15,
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=sft_args,
        train_dataset=sft_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    model.save_pretrained(sft_out)
    tokenizer.save_pretrained(sft_out)
    print(f"[{char_name.upper()}] Saved SFT LoRA to {sft_out} ({time.time() - t_start:.1f}s)", flush=True)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # ================= STAGE 2: CROSS-DPO =================
    if os.path.exists(dpo_path):
        t_dpo = time.time()
        print(f"\n================ [{char_name.upper()}] STAGE 2: CROSS-DPO ================", flush=True)
        dpo_raw = [json.loads(line) for line in open(dpo_path) if line.strip()]
        # Format into conversational prompt / chosen / rejected strings using Qwen3 chat template
        dpo_formatted = []
        for row in dpo_raw:
            prompt_str = tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            )
            # Extract exact assistant completion string formatted by Qwen3 chat template
            def fmt_asst(asst_msg):
                full = tokenizer.apply_chat_template(
                    row["prompt"] + asst_msg, tokenize=False, add_generation_prompt=False
                )
                return full[len(prompt_str):]

            dpo_formatted.append({
                "prompt": prompt_str,
                "chosen": fmt_asst(row["chosen"]),
                "rejected": fmt_asst(row["rejected"]),
            })
        dpo_ds = Dataset.from_list(dpo_formatted)
        print(f"  Loaded {len(dpo_ds)} DPO pairs", flush=True)

        base_m = load_4bit_base(base_model_id)
        base_m = prepare_model_for_kbit_training(base_m, use_gradient_checkpointing=True)
        model = PeftModel.from_pretrained(base_m, sft_out, is_trainable=True)

        dpo_args = DPOConfig(
            output_dir=os.path.join(MODELS_DIR, f"_tmp_{char_name}_dpo"),
            num_train_epochs=dpo_epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=5.0e-6,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            beta=0.1,
            max_length=MAX_LEN,
            optim="paged_adamw_8bit",
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=42,
        )

        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,  # PEFT disables adapter automatically for reference logprobs!
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        model.save_pretrained(final_out)
        tokenizer.save_pretrained(final_out)
        print(f"[{char_name.upper()}] Saved FINAL SFT+DPO LoRA to {final_out} (DPO: {time.time() - t_dpo:.1f}s)", flush=True)

        del dpo_trainer, model, base_m
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[{char_name.upper()}] TOTAL TIME: {time.time() - t_start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B", help="Base Hugging Face model ID.")
    parser.add_argument("--characters", nargs="+", default=["borja", "joseba"])
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    args = parser.parse_args()

    for ch in args.characters:
        train_character(ch, args.base_model, sft_epochs=args.sft_epochs, dpo_epochs=args.dpo_epochs)


if __name__ == "__main__":
    main()
