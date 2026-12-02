import os
import re
import json
import time
import subprocess
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.cluster import AgglomerativeClustering
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
    AutoFeatureExtractor,
    AutoModelForAudioXVector,
)

INPUT_DIR = "/home/polaper/Descargas/dataset2"
WORK_DIR = "/home/polaper/qvmt-behavior-pipeline/work"
AUDIO_DIR = os.path.join(WORK_DIR, "audio")
SPEAKER_DIR = os.path.join(WORK_DIR, "speakers")
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(SPEAKER_DIR, exist_ok=True)

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".avi", ".mov")
WHISPER_MODEL = "openai/whisper-large-v3-turbo"
SV_MODEL = "microsoft/wavlm-base-plus-sv"
PAUSE_SPLIT_SEC = 0.40
DISTANCE_THRESHOLD = 0.30


def extract_wav(video_path: str, wav_path: str):
    if os.path.exists(wav_path):
        return
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
        wav_path,
    ]
    subprocess.run(cmd, check=True)


def extract_frame(video_path: str, timestamp: float, out_path: str):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, timestamp):.3f}",
        "-i", video_path,
        "-frames:v", "1", "-q:v", "2",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def words_to_utterances(word_chunks, video_stem, video_path, total_dur):
    """Group word-level timestamps into clean single-speaker utterances split by punctuation or pauses."""
    utts = []
    cur_words = []
    cur_start = None
    cur_end = None

    def flush():
        nonlocal cur_words, cur_start, cur_end
        if not cur_words:
            return
        text = "".join(cur_words).strip()
        text = re.sub(r"\s+", " ", text)
        if text and cur_start is not None:
            e = cur_end if (cur_end is not None and cur_end > cur_start) else min(total_dur, cur_start + 0.5)
            utts.append({
                "video": video_stem,
                "video_path": video_path,
                "start": round(float(cur_start), 3),
                "end": round(float(e), 3),
                "text": text,
            })
        cur_words = []
        cur_start = None
        cur_end = None

    for ch in word_chunks:
        w = ch.get("text") or ""
        ts = ch.get("timestamp")
        if not w.strip() or not ts or ts[0] is None:
            continue
        w_start = float(ts[0])
        w_end = float(ts[1]) if ts[1] is not None else min(total_dur, w_start + 0.25)

        # Pause split between previous word and current word
        if cur_words and cur_end is not None and (w_start - cur_end) >= PAUSE_SPLIT_SEC:
            flush()

        # Also split if current utterance exceeds 8 seconds at a comma/clause
        if cur_words and cur_start is not None and (w_start - cur_start) > 8.0 and cur_words[-1].rstrip().endswith(","):
            flush()

        if cur_start is None:
            cur_start = w_start
        cur_words.append(w)
        cur_end = w_end

        # Split on sentence-ending punctuation
        stripped = w.rstrip()
        if stripped.endswith((".", "?", "!", "…")) and not stripped.endswith("..."):
            flush()

    flush()
    return utts


def main():
    videos = sorted([
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(VIDEO_EXTS)
    ])
    if not videos:
        raise FileNotFoundError(f"No videos found in {INPUT_DIR}")
    print(f"Found {len(videos)} video(s): {[os.path.basename(v) for v in videos]}", flush=True)

    # 1. Transcribe with word-level timestamps
    print(f"Loading {WHISPER_MODEL} on CUDA (bf16)...", flush=True)
    t0 = time.time()
    asr_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER_MODEL,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    asr_proc = AutoProcessor.from_pretrained(WHISPER_MODEL)
    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model=asr_model,
        tokenizer=asr_proc.tokenizer,
        feature_extractor=asr_proc.feature_extractor,
        dtype=torch.bfloat16,
        device="cuda",
    )
    print(f"Loaded Whisper in {time.time() - t0:.1f}s", flush=True)

    all_segments = []
    audio_arrays = {}

    for vpath in videos:
        stem = os.path.splitext(os.path.basename(vpath))[0]
        wav_path = os.path.join(AUDIO_DIR, f"{stem}.wav")
        extract_wav(vpath, wav_path)
        wav, sr = sf.read(wav_path, dtype="float32")
        audio_arrays[stem] = (wav, sr, vpath)
        dur = len(wav) / sr
        print(f"\nTranscribing {os.path.basename(vpath)} ({dur:.1f}s) with word timestamps...", flush=True)

        t_tr = time.time()
        res = asr_pipe(
            {"array": wav, "sampling_rate": sr},
            return_timestamps="word",
            chunk_length_s=30,
            stride_length_s=5,
            batch_size=1,
            generate_kwargs={"language": "spanish", "task": "transcribe", "num_beams": 1},
        )
        utts = words_to_utterances(res.get("chunks", []), stem, vpath, dur)
        for u in utts:
            u["id"] = len(all_segments)
            all_segments.append(u)
        print(f"  Extracted {len(utts)} clean utterances in {time.time() - t_tr:.1f}s", flush=True)

    del asr_pipe, asr_model
    torch.cuda.empty_cache()

    # 2. Extract speaker embeddings for each utterance using WavLM-base-plus-SV
    print(f"\nLoading speaker embedding model ({SV_MODEL})...", flush=True)
    t_sv = time.time()
    feat_extractor = AutoFeatureExtractor.from_pretrained(SV_MODEL)
    sv_model = AutoModelForAudioXVector.from_pretrained(SV_MODEL).to("cuda").eval()

    embeddings = []
    long_mask = []
    for seg in all_segments:
        wav, sr, _ = audio_arrays[seg["video"]]
        dur_seg = seg["end"] - seg["start"]
        s_idx = int(seg["start"] * sr)
        e_idx = int(seg["end"] * sr)
        # Pad very short segments slightly just for WavLM min conv length, mark as short
        min_len = int(0.5 * sr)
        if e_idx - s_idx < min_len:
            mid = (s_idx + e_idx) // 2
            s_idx = max(0, mid - min_len // 2)
            e_idx = min(len(wav), s_idx + min_len)
        max_len = int(6.0 * sr)
        if e_idx - s_idx > max_len:
            e_idx = s_idx + max_len
        clip = wav[s_idx:e_idx]
        if len(clip) < int(0.25 * sr):
            embeddings.append(np.zeros(512, dtype=np.float32))
            long_mask.append(False)
            continue
        inputs = feat_extractor(clip, sampling_rate=sr, return_tensors="pt").to("cuda")
        with torch.no_grad():
            emb = sv_model(**inputs).embeddings
            emb = F.normalize(emb, dim=-1)[0].cpu().numpy()
        embeddings.append(emb)
        long_mask.append(dur_seg >= 0.8)

    embs = np.stack(embeddings)
    long_mask = np.array(long_mask)
    print(f"Computed {len(embs)} embeddings ({long_mask.sum()} >=0.8s) in {time.time() - t_sv:.1f}s", flush=True)

    # 3. Fit clustering ONLY on clean >=0.8s utterances, then assign short ones to nearest centroid!
    long_embs = embs[long_mask]
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=DISTANCE_THRESHOLD,
    )
    long_labels = clustering.fit_predict(long_embs)

    # Keep clusters with >= 8 utterances as main speakers; compute centroids
    unique, counts = np.unique(long_labels, return_counts=True)
    order = unique[np.argsort(-counts)]
    main_clusters = [c for c, cnt in zip(unique, counts) if cnt >= 8]
    main_clusters.sort(key=lambda c: -counts[list(unique).index(c)])
    if not main_clusters:
        main_clusters = list(order[:4])

    centroids = []
    for c in main_clusters:
        cen = long_embs[long_labels == c].mean(axis=0)
        cen = cen / (np.linalg.norm(cen) + 1e-8)
        centroids.append(cen)
    centroids = np.stack(centroids)  # (K, 512)

    # Assign every utterance to nearest main centroid (or OTHER if cosine sim < 0.50)
    sims = embs @ centroids.T
    best_cid = np.argmax(sims, axis=1)
    best_sim = np.max(sims, axis=1)

    for i, seg in enumerate(all_segments):
        if best_sim[i] >= 0.45:
            seg["cluster"] = f"SPEAKER_{best_cid[i]:02d}"
        else:
            seg["cluster"] = "SPEAKER_OTHER"
        seg["speaker_sim"] = round(float(best_sim[i]), 3)

    # Clean old speaker sheets
    for old in os.listdir(SPEAKER_DIR):
        if old.endswith(".jpg"):
            os.remove(os.path.join(SPEAKER_DIR, old))

    print(f"\n=== DETECTED {len(main_clusters)} MAIN SPEAKER CLUSTERS ===", flush=True)
    cluster_summary = {}
    for cid in range(len(main_clusters)):
        cname = f"SPEAKER_{cid:02d}"
        csegs = [s for s in all_segments if s["cluster"] == cname]
        total_dur = sum(s["end"] - s["start"] for s in csegs)
        # Pick 6 high-confidence, >=1.2s segments spread across the video
        good = [s for s in csegs if (s["end"] - s["start"]) >= 1.2 and s["speaker_sim"] >= 0.70] or csegs
        idxs = np.linspace(0, len(good) - 1, min(6, len(good)), dtype=int)
        samples = [good[i] for i in idxs]

        print(f"\n{cname}: {len(csegs)} utterances ({total_dur:.1f}s)", flush=True)
        for s in samples:
            print(f"  [{s['start']:6.1f}s | sim={s['speaker_sim']:.2f}] {s['text']}", flush=True)

        sheet = Image.new("RGB", (3 * 320, 2 * 240 + 28), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 6), f"{cname} ({len(csegs)} utts, {total_dur:.0f}s)", fill=(255, 255, 255))
        for k, s in enumerate(samples):
            tmp_jpg = os.path.join(SPEAKER_DIR, f"_tmp_{cid}_{k}.jpg")
            mid_t = 0.5 * (s["start"] + s["end"])
            extract_frame(s["video_path"], mid_t, tmp_jpg)
            if os.path.exists(tmp_jpg):
                im = Image.open(tmp_jpg).convert("RGB").resize((320, 240), Image.LANCZOS)
                r, c = divmod(k, 3)
                sheet.paste(im, (c * 320, 28 + r * 240))
                os.remove(tmp_jpg)
        sheet_path = os.path.join(SPEAKER_DIR, f"{cname}.jpg")
        sheet.save(sheet_path, quality=90)
        cluster_summary[cname] = {
            "count": len(csegs),
            "duration_sec": round(total_dur, 1),
            "sheet": sheet_path,
            "samples": [{"start": s["start"], "sim": s["speaker_sim"], "text": s["text"]} for s in samples],
        }

    out_json = os.path.join(WORK_DIR, "transcripts.json")
    with open(out_json, "w") as f:
        json.dump(all_segments, f, indent=2, ensure_ascii=False)
    with open(os.path.join(WORK_DIR, "cluster_summary.json"), "w") as f:
        json.dump(cluster_summary, f, indent=2, ensure_ascii=False)
    np.savez_compressed(
        os.path.join(WORK_DIR, "speaker_embeddings.npz"),
        embeddings=embs,
        centroids=centroids,
        best_cid=best_cid,
        best_sim=best_sim,
    )
    print(f"\nSaved {len(all_segments)} utterances to {out_json}", flush=True)


if __name__ == "__main__":
    main()
