# ADR-0002: Diagnóstico y pulido del pipeline (v1 → v2)

- **Estado:** Aceptado
- **Fecha:** 2026-12-02

## Problemas detectados durante las pruebas reales sobre `videoplayback.mp4` (21.6 min)
1. **Conflicto CUDA 12 vs. CUDA 13 en `faster-whisper` (`ctranslate2`):**
   - PyTorch 2.15 instala CUDA 13 (`libcublas.so.13`), mientras `ctranslate2` buscaba `libcublas.so.12`.
   - *Solución:* usar `openai/whisper-large-v3-turbo` directamente en `transformers` sobre PyTorch CUDA 13 (`bf16`).
2. **Segmentos largos mezclando varios hablantes:**
   - El modo `return_timestamps=True` agrupó 21.6 min en solo 174 bloques de 15–25 s donde Borja y Joseba hablaban juntos.
   - *Solución:* `return_timestamps="word"` (`batch_size=1`, `num_beams=1` para evitar OOM por mapas de atención DTW) + división por pausas (`>=0.40s`) y puntuación (`. ? !`), logrando **611 intervenciones limpias**.
3. **Voces masculinas cercanas en clustering no supervisado:**
   - `WavLM-SV` separó limpiamente voz femenina (`Verónica`, `sim=0.96`), pero agrupó inicialmente a Borja y Joseba en un solo cluster.
   - *Solución:* anclas semi-supervisadas multimodales (**Borja solo frente a la webcam en `habitacion` + menciones a `"Joseba"`** vs. **frases masculinas cortas llamando `"Borja"`**), logrando una separación clara (`Δ = +0.05` a `+0.11`) combinada con visión y contexto textual.
4. **`<think>` repetitivos y emociones en `"neutral"` (v1 con `Qwen3-4B` greedy):**
   - Con `Qwen3-4B` (`do_sample=False`), el modelo repetía frases de `<think>` al fusionar turnos consecutivos y copiaba `neutral` de planos estáticos del VLM.
   - *Solución (v2):* subida a **`Qwen/Qwen3-8B` en 4-bit NF4** (`temperature=0.65`, `repetition_penalty=1.12`), ejemplos *few-shot* de `<think>` coloquial, deduplicación de pensamientos al unir turnos, normalización de objetos al español e inferencia explícita de emociones desde el diálogo.

## Resultado medido (1 vídeo de 21.6 min)
- `borja_sft.jsonl`: **115 escenas multi-turno**, **181 turnos `assistant`** (100% JSON válido, 0 `<think>` filtrados).
- `joseba_sft.jsonl`: **68 escenas multi-turno**, **115 turnos `assistant`** (100% JSON válido, 0 `<think>` filtrados).
- Emociones equilibradas (`nervous`: 175, `deadpan`: 99, `smug`: 81, `defensive`: 71, `annoyed`: 68, `confused`: 40, `neutral`: solo 18).
