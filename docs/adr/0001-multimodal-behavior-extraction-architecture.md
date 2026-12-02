# ADR-0001: Arquitectura de extracción multimodal para modelos de comportamiento (Multi-LoRA)

- **Estado:** Aceptado
- **Fecha:** 2026-12-02

## Contexto
Se busca entrenar dos modelos de lenguaje pequeños (SLMs) que adopten la identidad, el razonamiento interno y el comportamiento en un entorno 3D de dos personajes con psicologías opuestas (**Borja** y **Joseba**), a partir de episodios reales en vídeo, ejecutando todo el pipeline localmente en una **NVIDIA RTX 5070 Ti (16 GB VRAM)**.

## Decisiones técnicas
1. **Un único modelo base + 2 LoRAs intercambiables (Multi-LoRA):**
   - Base prevista para entrenamiento e inferencia: `Qwen/Qwen3-4B` (español coloquial natural, soporte nativo de `<think>...</think>`, servible en paralelo con `vLLM --enable-lora`).
   - Cada personaje se entrena en un adaptador independiente (`borja.lora` y `joseba.lora`) con un `system` corto (identidad + contrato de acciones 3D) para que la psicología viva en los pesos y no dependa de prompts largos.
2. **Pipeline multimodal (Audio + Fotogramas + LLM) en lugar de solo audio:**
   - Transcribir solo audio pierde el lugar, los objetos presentes, los gestos y las expresiones.
   - Se combinan 3 etapas locales sin modelos *gated*:
     1. **`openai/whisper-large-v3-turbo`** (PyTorch CUDA 13, `return_timestamps="word"`) + **`microsoft/wavlm-base-plus-sv`** para extraer intervenciones individuales con timestamps y embeddings de voz.
     2. **`Qwen/Qwen2.5-VL-3B-Instruct`** sobre fotogramas clave (cada ≥1.8 s) para anotar `location`, `characters`, `objects`, `action` y `emotion`.
     3. **`Qwen/Qwen3-8B` (4-bit NF4)** para consolidar hablantes, separar réplicas rápidas sin pausa, inferir emociones reales del diálogo y reconstruir el pensamiento privado `<think>` en 1ª persona.
3. **Mente privada, acciones públicas (cero fuga de `<think>`):**
   - Cada escena compartida se divide en dos vistas (`borja_sft.jsonl` y `joseba_sft.jsonl`).
   - El personaje objetivo aparece siempre en `assistant` (con `<think>` + JSON de acción/habla).
   - El entorno y los demás personajes aparecen en `user` **sin su `<think>`**, eliminando cualquier desajuste entre entrenamiento e inferencia en vivo.
