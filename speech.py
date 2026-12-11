import asyncio
import os
import wave

import edge_tts
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
import librosa
import numpy as np
from tqdm import tqdm

INDIAN_LANGS = {"hi", "mr", "ta", "te", "bn", "gu", "kn", "ml", "pa", "ur", "as", "sa", "sd", "ne"}


def get_voice_pair(lang):
    # return indian english voices for indian languages else us english
    if lang in INDIAN_LANGS:
        return ("en-IN-PrabhatNeural", "en-IN-NeerjaNeural")
    return ("en-US-AndrewNeural", "en-US-AriaNeural")


def detect_gender(wf, start, end, male_voice, female_voice, sr=16000):
    # classify speaker gender in constant time using loud voiced frames
    wf.setpos(min(wf.getnframes(), max(0, int(start * sr))))
    raw = wf.readframes(min(sr * 3, max(0, int((end - start) * sr))))
    clip = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)[: sr * 3]
    if len(clip) < 2048 or np.sqrt(np.mean(clip * clip)) < 0.01:
        return male_voice
    f0 = librosa.yin(clip, fmin=75, fmax=280, sr=sr, hop_length=512)
    rms = librosa.feature.rms(y=clip, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    mask = (rms[:n] > 0.35 * np.max(rms[:n])) & (f0[:n] > 80) & (f0[:n] < 270)
    return female_voice if np.any(mask) and float(np.median(f0[:n][mask])) >= 165 else male_voice


def load_whisper():
    # choose cuda float16 if available otherwise cpu int8 with all threads
    try:
        import torch

        if torch.cuda.is_available():
            return WhisperModel("small", device="cuda", compute_type="float16")
    except ImportError:
        pass
    return WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)


def translate_audio(audio_path):
    # transcribe and translate speech quickly with greedy decoding and vad
    model = load_whisper()
    segments, info = model.transcribe(
        audio_path,
        task="translate",
        beam_size=3,
        vad_filter=True,
        vad_parameters={"threshold": 0.3},
        condition_on_previous_text=False,
        word_timestamps=True,
    )
    lang = info.language
    male_voice, female_voice = get_voice_pair(lang)
    print(f"  detected language {lang}")
    items = []
    with wave.open(audio_path, "rb") as wf:
        for seg in segments:
            text = seg.text.strip()
            if not any(c.isalnum() for c in text):
                continue
            start = seg.words[0].start if seg.words else seg.start
            end = seg.words[-1].end if seg.words else seg.end
            voice = detect_gender(wf, start, end, male_voice, female_voice)
            items.append((start, end, text, voice))
            print(f"  [{start:.2f}s -> {end:.2f}s] ({voice}) {text}")
    return items, lang


def get_speech_spans(audio_path, sr=16000):
    # detect exact speech spans in chunks so no original words remain
    opts = VadOptions(threshold=0.35, min_silence_duration_ms=150, speech_pad_ms=250)
    spans = []
    with wave.open(audio_path, "rb") as wf:
        pos = 0
        while True:
            raw = wf.readframes(sr * 60)
            if not raw:
                break
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            for sp in get_speech_timestamps(chunk, opts):
                if np.max(np.abs(chunk[sp["start"] : sp["end"]])) > 0.02:
                    spans.append(((pos + sp["start"]) / sr, (pos + sp["end"]) / sr))
            pos += len(chunk)
    return spans


async def tts_one(sem, text, voice, out_path, pbar):
    # generate speech clip with semaphore limit and skip existing files
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        pbar.update(1)
        return out_path
    async with sem:
        for attempt in range(2):
            try:
                await edge_tts.Communicate(text, voice).save(out_path)
                pbar.update(1)
                return out_path
            except Exception:
                if attempt == 1:
                    pbar.update(1)
                    return None
                await asyncio.sleep(0.5)


async def generate_tts(segments, tmp_dir, lang="en"):
    # run up to 8 concurrent edge tts requests using accent matched voices
    male_voice, female_voice = get_voice_pair(lang)
    print(f"  using voices {male_voice} and {female_voice}")
    sem = asyncio.Semaphore(8)
    with tqdm(total=len(segments), desc="tts") as pbar:
        tasks = [
            tts_one(sem, text, voice, os.path.join(tmp_dir, f"tts_{i}.mp3"), pbar)
            for i, (_, _, text, voice) in enumerate(segments)
        ]
        return await asyncio.gather(*tasks)
