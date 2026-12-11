from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import wave

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent
from scipy.io.wavfile import write as write_wav
from tqdm import tqdm

RATE = 24000


def prepare_clip(args):
    # decode clip trim silence and run atempo only if longer than slot
    idx, start, end, mp3_path, tmp_dir = args
    if not mp3_path or not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
        return None
    clip = AudioSegment.from_file(mp3_path)
    ranges = detect_nonsilent(clip, min_silence_len=40, silence_thresh=-50)
    if ranges:
        clip = clip[max(0, ranges[0][0] - 50) : min(len(clip), ranges[-1][1] + 50)]
    if len(clip) == 0:
        return None
    clip_dur = len(clip) / 1000.0
    slot_dur = max(end - start, 0.1)
    if clip_dur > slot_dur:
        speed = min(1.5, clip_dur / slot_dur)
        if speed > 1.02:
            trimmed = os.path.join(tmp_dir, f"trim_{idx}.wav")
            synced = os.path.join(tmp_dir, f"sync_{idx}.wav")
            clip.export(trimmed, format="wav")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", trimmed, "-af", f"atempo={speed:.3f}", "-ar", str(RATE), "-ac", "1", synced],
                check=True,
            )
            clip = AudioSegment.from_wav(synced)
    clip = clip.set_frame_rate(RATE).set_channels(1).set_sample_width(2)
    samples = np.array(clip.get_array_of_samples(), dtype=np.float32) / 32768.0
    return start, samples


def mix_music(orig_wav, segments, mute_spans, dub):
    # keep background music outside speech while silencing original voices
    step = RATE // 100
    with wave.open(orig_wav, "rb") as wf:
        orig_len = wf.getnframes()
        total = max(orig_len, len(dub))
        gain = np.ones(total // step + 2, dtype=np.float32)
        for start, end, _, _ in segments:
            gain[max(0, int((start - 0.2) * 100)) : min(len(gain), int((end + 0.2) * 100) + 1)] = 0.0
        for start, end in mute_spans:
            gain[max(0, int(start * 100)) : min(len(gain), int(end * 100) + 1)] = 0.0
        gain = np.convolve(np.pad(gain, 5, mode="edge"), np.ones(11, dtype=np.float32) / 11, mode="valid")
        probe = np.frombuffer(wf.readframes(min(orig_len, RATE * 60)), dtype=np.int16).reshape(-1, 2).astype(np.float32)
        is_stereo = len(probe) > 0 and np.std(probe[:, 0] - probe[:, 1]) > 0.15 * (np.std(probe[:, 0] + probe[:, 1]) + 1e-6)
        wf.rewind()
        mix = np.zeros((total, 2), dtype=np.int16)
        pos = 0
        while pos < total:
            n = min(RATE, total - pos)
            raw = wf.readframes(n)
            pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0 if raw else np.zeros((0, 2), dtype=np.float32)
            if len(pcm) < n:
                pcm = np.pad(pcm, ((0, n - len(pcm)), (0, 0)))
            g = gain[np.clip((pos + np.arange(n)) // step, 0, len(gain) - 1)][:, None]
            mid = (pcm[:, :1] + pcm[:, 1:]) * 0.5
            side = (pcm[:, :1] - pcm[:, 1:]) * 0.5
            bg = np.hstack([mid * g + side * (0.6 + 0.4 * g), mid * g - side * (0.6 + 0.4 * g)]) if is_stereo else np.hstack([mid * g, mid * g])
            d = dub[pos : pos + n] if pos < len(dub) else np.zeros(0, dtype=np.float32)
            if len(d) < n:
                d = np.pad(d, (0, n - len(d)))
            mix[pos : pos + n] = (np.clip(bg + d[:, None], -1.0, 1.0) * 32767.0).astype(np.int16)
            pos += n
        return mix


def build_dubbed_audio(segments, tts_paths, mute_spans, orig_wav, tmp_dir, out_wav):
    # mix all prepared clips with background music in linear time
    jobs = [(i, s, e, p, tmp_dir) for i, ((s, e, _, _), p) in enumerate(zip(segments, tts_paths))]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        prepared = [r for r in tqdm(pool.map(prepare_clip, jobs), total=len(jobs), desc="sync") if r]
    if not prepared:
        sys.exit("no dubbed audio clips created")
    total_samples = max(max(0, int(start * RATE)) + len(samples) for start, samples in prepared)
    out = np.zeros(total_samples, dtype=np.float32)
    for start, samples in prepared:
        pos = max(0, int(start * RATE))
        out[pos : pos + len(samples)] += samples
    write_wav(out_wav, RATE, mix_music(orig_wav, segments, mute_spans, out))


def merge_video_audio(video_path, dubbed_wav, output_path):
    # mux dubbed audio into mp4 without reencoding video
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", dubbed_wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-map", "0:v:0", "-map", "1:a:0", output_path],
        check=True,
    )
