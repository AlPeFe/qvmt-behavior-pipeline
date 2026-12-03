import os
import time
from huggingface_hub import HfApi

TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=TOKEN) if TOKEN else HfApi()
USER = api.whoami()["name"]

BASE_DIR = "/home/polaper/qvmt-behavior-pipeline"
MODELS_DIR = os.path.join(BASE_DIR, "models")
GITHUB_URL = "https://github.com/AlPeFe/qvmt-behavior-pipeline"
BASE_MODEL = "Qwen/Qwen3-4B"

BORJA_REPO = f"{USER}/qwen3-4b-qvmt-borja-lora"
JOSEBA_REPO = f"{USER}/qwen3-4b-qvmt-joseba-lora"


def make_card(char_display: str, char_key: str, repo_id: str, other_repo: str, n_sft: str, n_dpo: str, desc: str) -> str:
    return f"""---
license: apache-2.0
base_model: {BASE_MODEL}
language:
  - es
tags:
  - lora
  - peft
  - qwen3
  - roleplay
  - behavior-model
  - multi-lora
  - sft
  - dpo
---

# Qwen3-4B Behavior LoRA — {char_display} (QVMT)

Adaptador **LoRA de comportamiento** (`r=32`, `alpha=32`, SFT 3 epochs + DPO cruzado 1 epoch sobre `{BASE_MODEL}`) para el personaje **{char_display}** dentro de un entorno interactivo 3D multi-agente (**pensamiento privado `<think>` + acciones y diálogo en JSON**).

- **Perfil:** {desc}
- **Datos de entrenamiento:** {n_sft} + {n_dpo} (extraídos con pipeline multimodal Whisper + WavLM + Qwen2.5-VL + Qwen3-8B + grounding anti-IA).
- **Código, pipeline y ADRs:** {GITHUB_URL}
- **Personaje compañero (Multi-LoRA):** [{other_repo}](https://huggingface.co/{other_repo})

## Formato de entrada / salida

- **`user`:** estado del entorno 3D + acciones/diálogos públicos de los demás personajes (sin `<think>` ajeno).
- **`assistant`:** pensamiento privado `<think>...</think>` seguido de JSON tipado:
  `{{"action": "...", "target": "...", "emotion": "...", "speech": "..."}}`

## Uso rápido (`transformers` + `peft` Multi-LoRA)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_id = "{BASE_MODEL}"
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="cuda")
model = PeftModel.from_pretrained(base, "{BORJA_REPO}", adapter_name="borja")
model.load_adapter("{JOSEBA_REPO}", adapter_name="joseba")

model.set_adapter("{char_key}")
messages = [
    {{
        "role": "system",
        "content": (
            "Eres {'Borja Pérez y vives en Basauri con tu amigo Joseba.' if char_key == 'borja' else 'Joseba y eres el mejor amigo de Borja en Basauri.'}\\n"
            "Responde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\\n"
            '{{"action": "...", "target": "...", "emotion": "...", "speech": "..."}}\\n'
            "Acciones válidas: look_at_camera, sit, stand, walk_to, pace_nervously, gesticulate, point_at, check_phone, read, drink, eat, sigh, idle, open_fridge."
        ),
    }},
    {{
        "role": "user",
        "content": '[LUGAR: salon | OBJETOS: sofa, tv, movil | PRESENTES: nadie (solo)]\\nChat: "¿Eres una inteligencia artificial?"',
    }},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok([prompt], return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```
"""


def upload_lora(repo_id: str, folder: str, card_text: str):
    t0 = time.time()
    print(f"\n=== Creating & uploading {repo_id} ===", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write(card_text)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Qwen3-4B SFT+DPO behavior LoRA & Model Card",
    )
    print(f"Uploaded {repo_id} in {time.time() - t0:.1f}s -> https://huggingface.co/{repo_id}", flush=True)


def main():
    borja_card = make_card(
        "Borja", "borja", BORJA_REPO, JOSEBA_REPO,
        "693 escenas SFT (620 reales + 73 grounding)",
        "262 pares DPO cruzados",
        "egocéntrico, dramático, excusas imposibles, cero autocrítica, español coloquial de Basauri",
    )
    joseba_card = make_card(
        "Joseba", "joseba", JOSEBA_REPO, BORJA_REPO,
        "469 escenas SFT (398 reales + 71 grounding)",
        "264 pares DPO cruzados",
        "pragmático, seco, irónico, zascas cortos que bajan a Borja a la tierra",
    )
    upload_lora(BORJA_REPO, os.path.join(MODELS_DIR, "borja_lora"), borja_card)
    upload_lora(JOSEBA_REPO, os.path.join(MODELS_DIR, "joseba_lora"), joseba_card)
    print("\nBOTH LORAS UPLOADED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
