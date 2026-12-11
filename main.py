import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

# silence huggingface symlink warning on windows
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from audio import build_dubbed_audio, merge_video_audio
from speech import generate_tts, get_speech_spans, translate_audio


def get_ytdlp():
    # use local ytdlp executable if present
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yt-dlp.exe")
    return local if os.path.exists(local) else (shutil.which("yt-dlp") or sys.exit("yt-dlp not found"))


def get_output_path(url):
    # build output file path inside output folder using yt link
    os.makedirs("output", exist_ok=True)
    name = re.sub(r"^https?://(www\.)?", "", url).strip("/")
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")[:80] or "dubbed"
    return os.path.join("output", f"{name}.mp4")


def download_and_extract(url, video_path, audio_path, orig_wav):
    # download video at 720p max and extract speech wav plus stereo background wav
    ytdlp = get_ytdlp()
    fmt = "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/bv*[height<=720]+ba/b"
    cmd = [ytdlp, "--no-playlist", "-f", fmt, "--merge-output-format", "mp4", "--remux-video", "mp4", "-o", video_path]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd.append(url)
    subprocess.run(cmd, check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path, "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "2", orig_wav],
        check=True,
    )


def main():
    # run full youtube dubbing pipeline and report stage timings
    if len(sys.argv) < 2:
        sys.exit("usage: python main.py <youtube_url> [output_mp4]")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found in path")
    url = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else get_output_path(url)
    total_start = time.time()

    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = os.path.join(tmp_dir, "video.mp4")
        audio_path = os.path.join(tmp_dir, "audio.wav")
        orig_wav = os.path.join(tmp_dir, "orig.wav")
        dubbed_wav = os.path.join(tmp_dir, "dubbed.wav")

        t0 = time.time()
        print("[1/4] downloading video and extracting audio")
        download_and_extract(url, video_path, audio_path, orig_wav)
        print(f"stage 1 elapsed {time.time() - t0:.1f}s")

        t0 = time.time()
        print("[2/4] transcribing and translating to english")
        segments, lang = translate_audio(audio_path)
        if not segments:
            sys.exit("no speech found in video")
        print(f"stage 2 elapsed {time.time() - t0:.1f}s")

        t0 = time.time()
        print(f"[3/4] generating english speech for {len(segments)} segments")
        tts_paths = asyncio.run(generate_tts(segments, tmp_dir, lang))
        print(f"stage 3 elapsed {time.time() - t0:.1f}s")

        t0 = time.time()
        print("[4/4] syncing audio keeping music and saving final video")
        mute_spans = get_speech_spans(audio_path)
        build_dubbed_audio(segments, tts_paths, mute_spans, orig_wav, tmp_dir, dubbed_wav)
        merge_video_audio(video_path, dubbed_wav, output_path)
        print(f"stage 4 elapsed {time.time() - t0:.1f}s")

    print(f"done saved {output_path} in {time.time() - total_start:.1f}s")
    if os.path.isdir("output"):
        print("output videos")
        for name in sorted(os.listdir("output")):
            print(f"  output/{name}")


if __name__ == "__main__":
    main()
