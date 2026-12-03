# QVMT Behavior Pipeline — Multimodal Video-to-SFT for Embodied SLMs

Pipeline multimodal 100% local (NVIDIA RTX 5070 Ti, 16 GB VRAM) para extraer **diálogos reales, entorno visual, objetos, acciones, emociones y pensamiento privado (`<think>`)** a partir de vídeos y generar datasets SFT listos para entrenar dos adaptadores **Multi-LoRA** (`borja.lora` y `joseba.lora`) que interactúen dentro de un entorno 3D.

> **Nota:** Este repositorio contiene únicamente scripts, metadatos, anotaciones y documentación. Los archivos de vídeo/audio originales, fotogramas extraídos y pesos de modelos están excluidos mediante `.gitignore`.

---

## Arquitectura del pipeline

```text
Vídeos locales (.mp4/.mkv/...)
   │
   ▼  [01_transcribe_diarize.py]
Whisper large-v3-turbo (word timestamps) + WavLM-base-plus-SV (huellas de voz)
   │  └─► work/transcripts.json + work/cluster_summary.json
   ▼  [02_annotate_frames_vlm.py]
ffmpeg (keyframes cada >=1.8s) + Qwen2.5-VL-3B-Instruct
   │  └─► work/transcripts_visual.json (lugar, personajes, objetos, gesto)
   ▼  [03_build_sft_datasets.py]
Anclas de voz multimodales + Qwen3-8B (4-bit NF4)
   │  └─► Separación de réplicas rápidas + emociones reales + <think> privado
   │  └─► Validación estricta (100% JSON válido, 0 fugas de <think> en user)
   ▼
dataset/borja_sft.jsonl   &   dataset/joseba_sft.jsonl   &   dataset/scenes_annotated.json
```

---

## Formato del dataset generado

Cada personaje se entrena como `assistant` con su pensamiento privado `<think>...</think>` + acción estructurada para el entorno 3D. El mundo exterior y lo que dicen/hacen los demás personajes llegan en `user` **sin su `<think>`** (mente privada, acciones públicas):

```json
{
  "messages": [
    {
      "role": "system",
      "content": "Eres Borja Pérez y vives en Basauri con tu amigo Joseba.\nResponde siempre con tu pensamiento privado en <think>...</think> seguido de un JSON:\n{\"action\": \"...\", \"target\": \"...\", \"emotion\": \"...\", \"speech\": \"...\"}\nAcciones válidas: look_at_camera, sit, stand, walk_to, pace_nervously, gesticulate, point_at, check_phone, read, drink, eat, sigh, idle."
    },
    {
      "role": "user",
      "content": "[LUGAR: salon | OBJETOS: sofa, movil | PRESENTES: Joseba]\nJoseba (sit): \"Eso es una puta mierda, Borja.\""
    },
    {
      "role": "assistant",
      "content": "<think>¡No puede ser! ¡Me han pillado!</think>\n{\"action\": \"sit\", \"target\": \"joseba\", \"emotion\": \"defensive\", \"speech\": \"¿Pero qué dices?\"}"
    }
  ]
}
```

---

## Estado actual (recuperación rápida)

### Completado hasta ahora (6 vídeos reales + Grounding + DPO + Multi-LoRA `Qwen3-4B`)
- **Escenas multimodales anotadas:** **702** (`batch_01`: 130 escenas / 1 vídeo · `batch_02`: 572 escenas / 5 vídeos).
- **Datasets SFT finales (reales + grounding anti-IA & acciones 3D):**
  - `dataset/borja_sft_final.jsonl`: **693 escenas** (620 reales + 73 grounding).
  - `dataset/joseba_sft_final.jsonl`: **469 escenas** (398 reales + 71 grounding).
- **Datasets DPO cruzados:**
  - `dataset/borja_dpo.jsonl`: **262 pares** (`22 anti_ai`, `120 cross_joseba`, `120 polite_ai`).
  - `dataset/joseba_dpo.jsonl`: **264 pares** (`25 anti_ai`, `119 cross_borja`, `120 polite_ai`).
- **Modelos entrenados y publicados en Hugging Face (`Qwen/Qwen3-4B`, QLoRA 4-bit SFT 3 epochs + DPO 1 epoch):**
  - **Borja LoRA (~390 MB):** https://huggingface.co/polaper/qwen3-4b-qvmt-borja-lora
  - **Joseba LoRA (~390 MB):** https://huggingface.co/polaper/qwen3-4b-qvmt-joseba-lora
- **Evaluación en vivo (`dataset/live_eval_sample.json`):** 100% JSON válido, 0 roturas de personaje en tests anti-IA (`"¿Eres una IA?"`, `"Explícame Kubernetes"`), intercambio de adaptadores Multi-LoRA en un solo `Qwen3-4B` en ~1.3–2.5 s/turno con `<think>` privado y acciones públicas.

### Próximo paso planificado
- **Entorno interactivo 3D (`07_sim_3d`):** conectar ambos LoRAs vía WebSocket a un salón 3D ligero (Three.js / Godot) con sofá, webcam, tele, nevera, burbujas de `<think>` privado y consola de Director para inyectar eventos en vivo.

---

## Cómo reproducir o retomar desde cero

### Requisitos
- Linux + GPU NVIDIA con ≥16 GB VRAM (probado en RTX 5070 Ti, CUDA 13.5)
- `ffmpeg` y `uv` instalados

### 1. Crear el entorno
```bash
uv venv --python 3.12
uv pip install torch torchaudio torchvision faster-whisper transformers accelerate \
  safetensors pillow huggingface_hub qwen-vl-utils scikit-learn soundfile scipy \
  librosa bitsandbytes
```

### 2. Colocar vídeos locales
Coloca tus `.mp4` / `.mkv` / `.webm` en la carpeta configurada en `INPUT_DIR` dentro de `01_transcribe_diarize.py` (por defecto `/home/polaper/Descargas/dataset2`).

### 3. Ejecutar las 3 fases del pipeline
```bash
# Fase 1: Transcripción palabra por palabra + embeddings de voz (~1.5 min por vídeo de 20 min)
.venv/bin/python 01_transcribe_diarize.py

# Fase 2: Extracción de keyframes + anotación visual del entorno (~4 min por vídeo de 20 min)
.venv/bin/python 02_annotate_frames_vlm.py

# Fase 3: Agrupación en escenas + diarización final + <think> + exportación SFT (~8 min por vídeo)
.venv/bin/python 03_build_sft_datasets.py
```

Los resultados listos para entrenar se guardan en `dataset/borja_sft.jsonl`, `dataset/joseba_sft.jsonl` y `dataset/scenes_annotated.json`.

---

## Decisiones de Arquitectura (ADRs)

- [ADR-0001: Arquitectura de extracción multimodal para modelos de comportamiento (Multi-LoRA)](docs/adr/0001-multimodal-behavior-extraction-architecture.md)
- [ADR-0002: Diagnóstico y pulido del pipeline (v1 → v2)](docs/adr/0002-polishing-think-emotions-and-voice-anchors.md)
