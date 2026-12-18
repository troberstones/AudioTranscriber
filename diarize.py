"""
Core WhisperX diarization pipeline.
Supports two transcription backends:
  - "faster-whisper"  CPU (ctranslate2 / int8) — works on all platforms
  - "mlx"             Apple Silicon GPU via MLX — macOS only
"""

import gc
import importlib
import inspect
import json
import platform
import re
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from typing import Callable, Optional

import numpy as np
import torch
import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers

# PyTorch 2.6 changed torch.load default to weights_only=True, breaking pyannote
# checkpoints that embed omegaconf objects. Restore pre-2.6 behavior for trusted
# HuggingFace weights by defaulting weights_only to False when not explicitly set.
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs["weights_only"] = False  # force — pyannote passes True explicitly
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat

IS_MACOS   = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"

# Maps model size names → mlx-community HuggingFace repos (macOS only)
MLX_REPOS = {
    "tiny":     "mlx-community/whisper-tiny-mlx",
    "base":     "mlx-community/whisper-base-mlx",
    "small":    "mlx-community/whisper-small-mlx",
    "medium":   "mlx-community/whisper-medium-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}

def importlib_check(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


MLX_AVAILABLE = IS_MACOS and importlib_check("mlx_whisper")


def get_device() -> tuple[str, str]:
    """
    Returns (whisper_device, pyannote_device).
    - faster-whisper (ctranslate2) supports CPU and CUDA, not MPS.
    - pyannote.audio supports MPS (macOS) and CUDA (Windows/Linux).
    - MLX backend handles its own device selection internally.
    """
    if torch.cuda.is_available():
        return "cuda", "cuda"
    if IS_MACOS and torch.backends.mps.is_available():
        return "cpu", "mps"   # ctranslate2 can't use MPS; pyannote can
    return "cpu", "cpu"


# Containers that carry a video track. ffmpeg demuxes the audio out of these,
# but a file with no audio stream at all needs a clearer error than ffmpeg's.
VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".mpg", ".mpeg", ".ts",
}


def load_audio(audio_path: str) -> np.ndarray:
    """
    Decode any ffmpeg-readable container — including video files such as .mp4 —
    to a 16 kHz mono float32 waveform. Every downstream stage reuses this array,
    so a large video is demuxed exactly once.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. It is required to decode audio, and to "
            "extract the audio track from video files such as .mp4. Install it with "
            "`brew install ffmpeg` (macOS), `winget install ffmpeg` (Windows), or "
            "from https://ffmpeg.org/download.html"
        )
    try:
        return whisperx.load_audio(audio_path)
    except RuntimeError as exc:
        name = Path(audio_path).name
        if Path(audio_path).suffix.lower() in VIDEO_SUFFIXES:
            raise RuntimeError(
                f"Could not extract an audio track from {name}. The file may be "
                f"video-only or corrupt.\n{exc}"
            ) from exc
        raise


def _free(*objs):
    """Delete models and flush GPU memory."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif IS_MACOS and torch.backends.mps.is_available():
        torch.mps.empty_cache()


@contextmanager
def _carry_prompt():
    """
    With condition_on_previous_text=False, mlx_whisper gives initial_prompt to the
    first 30-second window only, so names and vocabulary are lost after that.
    Re-supply it to every later window.
    """
    # The package re-exports a transcribe() function that hides the submodule name.
    module = importlib.import_module("mlx_whisper.transcribe")
    original = module.DecodingOptions
    first: list = []

    def options(**kwargs):
        if kwargs.get("prompt"):
            first[:] = kwargs["prompt"]
        elif first:
            kwargs["prompt"] = list(first)
        return original(**kwargs)

    module.DecodingOptions = options
    try:
        yield
    finally:
        module.DecodingOptions = original


@contextmanager
def _stream_mlx(on_line: Callable[[float, str], None]):
    """
    mlx_whisper returns only when the whole file is done, but in verbose mode it
    prints each segment as its window finishes. Catch those lines:
    on_line(end_seconds, "[mm:ss] text").
    """
    module = importlib.import_module("mlx_whisper.transcribe")

    def capture(*args, **_kwargs):
        match = re.match(r"\[([\d:.]+) --> ([\d:.]+)\](.*)", str(args[0]) if args else "")
        if not match:
            return  # other verbose chatter, e.g. language detection
        start, end = (
            sum(float(part) * 60 ** i for i, part in enumerate(reversed(t.split(":"))))
            for t in match.group(1, 2)
        )
        if match.group(3).strip():
            on_line(end, f"[{format_timestamp(start)}] {match.group(3).strip()}")

    module.print = capture  # shadows the builtin inside that module only
    try:
        yield
    finally:
        del module.print


def split_on_speaker_change(segments: list[dict], min_words: int = 2) -> list[dict]:
    """
    Split a segment where the voice changes partway through it, using per-word
    speakers. A run shorter than min_words stays with its neighbour, so one
    mislabelled word doesn't break up a sentence.
    """
    out: list[dict] = []
    for seg in segments:
        runs: list[list] = []  # [speaker, words]
        for word in seg.get("words") or []:
            speaker = word.get("speaker") or (runs[-1][0] if runs else seg.get("speaker"))
            if runs and runs[-1][0] == speaker:
                runs[-1][1].append(word)
            else:
                runs.append([speaker, [word]])

        merged: list[list] = []
        for speaker, words in runs:
            if merged and (len(words) < min_words or merged[-1][0] == speaker):
                merged[-1][1].extend(words)
            elif merged and len(merged[-1][1]) < min_words:
                merged[-1] = [speaker, merged[-1][1] + words]
            else:
                merged.append([speaker, list(words)])

        if len(merged) < 2:
            out.append(seg)
            continue
        start = seg.get("start", 0)
        for i, (speaker, words) in enumerate(merged):
            # Alignment leaves some tokens (numbers, symbols) without times.
            times = [w["end"] for w in words if isinstance(w.get("end"), (int, float))]
            end = seg.get("end", start) if i == len(merged) - 1 else max(times, default=start)
            out.append({
                "speaker": speaker,
                "start": start,
                "end": end,
                "text": " ".join(str(w.get("word", "")).strip() for w in words),
            })
            start = end
    return out


def collapse_repeats(segments: list[dict], max_run: int = 3) -> list[dict]:
    """
    Whisper sometimes loops, emitting the same short line dozens of times over a
    stretch of audio. Runs of more than `max_run` identical consecutive segments
    from the same speaker are merged into one segment spanning the run. Shorter
    runs are kept: "Yeah." three times in a row is plausible backchannel.
    """
    out: list[dict] = []
    i = 0
    while i < len(segments):
        j = i + 1
        key = (segments[i].get("text", "").strip().lower(), segments[i].get("speaker"))
        while j < len(segments) and (
            segments[j].get("text", "").strip().lower(), segments[j].get("speaker")
        ) == key:
            j += 1
        if j - i > max_run:
            merged = dict(segments[i])
            merged["end"] = segments[j - 1].get("end", merged.get("end", 0))
            out.append(merged)
        else:
            out.extend(segments[i:j])
        i = j
    return out


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    parts = []
    if h > 0:
        parts.append(f"{h}h")
    if m > 0 or h > 0:
        parts.append(f"{m}m")
    parts.append(f"{s}s")
    return " ".join(parts)


def build_markdown(
    segments: list[dict],
    audio_file: str,
    language: str,
    identify_speakers: bool = True,
) -> str:
    if not segments:
        return "# Meeting Transcript\n\nNo speech detected.\n"

    duration = segments[-1].get("end", 0)
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    meta = [
        f"**Date:** {date_str}",
        f"**Duration:** {format_duration(duration)}",
        f"**Language:** {language.upper()}",
    ]

    speaker_summary: list[str] = []
    if identify_speakers:
        speakers = sorted({seg.get("speaker", "Unknown") for seg in segments})
        meta.append(f"**Speakers detected:** {len(speakers)}")

        talk_time: dict[str, float] = defaultdict(float)
        for seg in segments:
            spk = seg.get("speaker", "Unknown")
            talk_time[spk] += seg.get("end", 0) - seg.get("start", 0)

        speaker_summary = ["## Speaker Summary", ""]
        for spk in speakers:
            pct = (talk_time[spk] / duration * 100) if duration > 0 else 0
            speaker_summary.append(
                f"- **{spk}**: {format_duration(talk_time[spk])} ({pct:.0f}%)"
            )

    # Two trailing spaces = markdown hard line break between metadata lines.
    lines = ["# Meeting Transcript", "", "  \n".join(meta), ""]
    if speaker_summary:
        lines += speaker_summary + [""]
    lines += ["---", "", "## Transcript", ""]

    if not identify_speakers:
        # No speakers to group by, so each segment stands alone behind its timestamp.
        for seg in segments:
            text = seg.get("text", "").strip()
            if not text:
                continue
            lines.append(f"`[{format_timestamp(seg.get('start', 0))}]` {text}")
            lines.append("")
        return "\n".join(lines)

    current_speaker = None
    buffer: list[str] = []

    def flush_buffer():
        if buffer:
            lines.append(" ".join(buffer).strip())
            lines.append("")
            buffer.clear()

    for seg in segments:
        speaker = seg.get("speaker", "Unknown")
        text = seg.get("text", "").strip()
        start = seg.get("start", 0)
        if not text:
            continue
        if speaker != current_speaker:
            flush_buffer()
            current_speaker = speaker
            lines.append(f"**{speaker}** `[{format_timestamp(start)}]`")
        buffer.append(text)

    flush_buffer()
    return "\n".join(lines)


def _word_entries(seg: dict, identify_speakers: bool) -> list[dict]:
    """Aligned words, one per whitespace-separated token of the segment text.
    Alignment can't place some tokens (numbers, symbols); those keep null times."""
    out = []
    for w in seg.get("words") or []:
        word = str(w.get("word", "")).strip()
        if not word:
            continue
        entry: dict = {
            "word": word,
            "start": round(w["start"], 3) if isinstance(w.get("start"), (int, float)) else None,
            "end": round(w["end"], 3) if isinstance(w.get("end"), (int, float)) else None,
        }
        if identify_speakers and w.get("speaker"):
            entry["speaker"] = w["speaker"]
        out.append(entry)
    return out


def build_json(
    segments: list[dict],
    audio_file: str,
    language: str,
    identify_speakers: bool = True,
    include_words: bool = False,
) -> dict:
    """The transcript as JSON. include_words keeps each segment's word timings
    (and, when diarized, the speaker of each word) — the grader worker needs
    them to place a handoff between students in the middle of a segment."""
    duration = segments[-1].get("end", 0) if segments else 0

    data: dict = {
        "title": Path(audio_file).stem,
        "date": datetime.now().isoformat(timespec="seconds"),
        "language": language,
        "duration_seconds": round(duration, 3),
    }
    if identify_speakers:
        data["speakers"] = sorted({seg.get("speaker", "Unknown") for seg in segments})

    out_segments = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        entry: dict = {}
        if identify_speakers:
            entry["speaker"] = seg.get("speaker", "Unknown")
        entry["start"] = round(seg.get("start", 0), 3)
        entry["end"] = round(seg.get("end", 0), 3)
        entry["text"] = text
        if include_words:
            words = _word_entries(seg, identify_speakers)
            if words:
                entry["words"] = words
        out_segments.append(entry)

    data["segments"] = out_segments
    return data


def transcribe(
    audio_path: str,
    hf_token: Optional[str] = None,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = None,
    backend: str = "mlx",
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    identify_speakers: bool = True,
    initial_prompt: Optional[str] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_text: Optional[Callable[[str], None]] = None,
) -> tuple[list[dict], str]:
    """
    Transcribe → align → diarize → assign speakers, writing nothing to disk.

    Returns (segments, detected_language). Each segment keeps its aligned
    "words" (with a "speaker" each when diarized); build_json(...,
    include_words=True) carries them into the JSON.

    With identify_speakers=False the diarization and speaker-assignment stages are
    skipped entirely — the output is a plain timestamped transcript, no hf_token is
    needed, and the slowest stage of the pipeline is avoided.

    on_progress(fraction: float, message: str) is called at each step and as a
    step advances. on_text(line) receives transcript lines, without speakers, as
    soon as they exist.
    """
    if identify_speakers and not hf_token:
        raise ValueError(
            "A HuggingFace token is required for speaker diarization. Set HF_TOKEN "
            "in .env, or pass identify_speakers=False to transcribe without it."
        )

    def progress(frac: float, msg: str):
        if on_progress:
            on_progress(frac, msg)

    def span(start: float, end: float, msg: str):
        """A whisperx callback (0–100) mapped onto part of the overall bar."""
        return lambda pct: progress(start + (end - start) * min(pct, 100) / 100, msg)

    whisper_device, pyannote_device = get_device()

    # ── Step 0: Decode to a waveform ──────────────────────────────────────────
    # Done once up front so video containers (.mp4, .mov, …) are demuxed a single
    # time and the same array feeds transcription, alignment and diarization.
    progress(0.02, "Decoding audio...")
    audio = load_audio(audio_path)

    # ── Step 1: Transcribe ────────────────────────────────────────────────────
    if backend == "mlx":
        import mlx_whisper
        repo = MLX_REPOS.get(model_size, MLX_REPOS["large-v3-turbo"])
        progress(0.05, "Loading Whisper model (MLX / Apple Silicon GPU)...")
        total = max(len(audio) / 16000, 1)

        def on_line(end: float, line: str):
            progress(0.05 + 0.45 * min(end / total, 1), "Transcribing...")
            if on_text:
                on_text(line)

        with _carry_prompt(), _stream_mlx(on_line):
            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=repo,
                language=language,
                verbose=True,  # prints segments as they finish; see _stream_mlx
                # word_timestamps is required by hallucination_silence_threshold.
                word_timestamps=True,
                # Without VAD, Whisper loops or invents text over silence; breaking the
                # feedback from previous text and skipping silent gaps contains that.
                condition_on_previous_text=False,
                hallucination_silence_threshold=2.0,
                initial_prompt=initial_prompt,
            )
        progress(0.50, "Transcription complete")
        detected_lang = result.get("language", language or "en")

    else:  # faster-whisper
        compute_type = "float16" if whisper_device == "cuda" else "int8"
        device_label = whisper_device.upper()
        progress(0.05, f"Loading Whisper model (faster-whisper / {device_label})...")
        model = whisperx.load_model(
            model_size, whisper_device, compute_type=compute_type, language=language,
            asr_options={"initial_prompt": initial_prompt, "condition_on_previous_text": False},
        )
        progress(0.10, f"Transcribing audio ({device_label})...")
        result = model.transcribe(
            audio, batch_size=16 if whisper_device == "cuda" else 8,
            progress_callback=span(0.10, 0.50, f"Transcribing audio ({device_label})..."),
        )
        _free(model)
        progress(0.50, "Transcription complete")
        if on_text:
            for seg in result["segments"]:
                on_text(f"[{format_timestamp(seg.get('start', 0))}] {seg.get('text', '').strip()}")
        detected_lang = result.get("language", language or "en")

    # ── Step 2: Align word timestamps ─────────────────────────────────────────
    progress(0.50, "Aligning word timestamps...")
    align_model, metadata = whisperx.load_align_model(
        language_code=detected_lang, device="cpu"
    )
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, "cpu",
        return_char_alignments=False,
        progress_callback=span(0.50, 0.60, "Aligning word timestamps..."),
    )
    _free(align_model)

    # ── Steps 3 & 4: Diarize and assign speakers ──────────────────────────────
    if identify_speakers:
        progress(0.60, f"Running speaker diarization ({pyannote_device.upper()})...")
        # whisperx 3.8 renamed the auth kwarg use_auth_token → token.
        token_kwarg = (
            "token"
            if "token" in inspect.signature(DiarizationPipeline.__init__).parameters
            else "use_auth_token"
        )
        diarize_model = DiarizationPipeline(
            device=pyannote_device, **{token_kwarg: hf_token}
        )

        diarize_kwargs: dict = {}
        if num_speakers is not None:
            diarize_kwargs["num_speakers"] = num_speakers
        else:
            if min_speakers is not None:
                diarize_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                diarize_kwargs["max_speakers"] = max_speakers

        diarize_segments = diarize_model(
            audio, **diarize_kwargs,
            progress_callback=span(0.60, 0.90, f"Running speaker diarization ({pyannote_device.upper()})..."),
        )
        _free(diarize_model)

        progress(0.90, "Assigning speaker labels...")
        result = assign_word_speakers(diarize_segments, result)
    else:
        progress(0.90, "Skipping speaker diarization")

    segments = collapse_repeats(result["segments"])
    return segments, detected_lang


def run(
    audio_path: str,
    hf_token: Optional[str] = None,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = None,
    backend: str = "mlx",
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    identify_speakers: bool = True,
    include_json: bool = True,
    output_dir: str = "outputs",
    initial_prompt: Optional[str] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_text: Optional[Callable[[str], None]] = None,
) -> tuple[str, Optional[str], str]:
    """
    Full pipeline: transcribe() → write outputs (.md, and .json if include_json).

    on_progress(fraction: float, message: str) is called at each step.
    Returns (markdown_path, json_path_or_None, markdown_text).
    """
    segments, detected_lang = transcribe(
        audio_path,
        hf_token=hf_token,
        model_size=model_size,
        language=language,
        backend=backend,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        identify_speakers=identify_speakers,
        initial_prompt=initial_prompt,
        on_progress=on_progress,
        on_text=on_text,
    )

    def progress(frac: float, msg: str):
        if on_progress:
            on_progress(frac, msg)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(audio_path).stem

    # ── Step 5: Write outputs ─────────────────────────────────────────────────
    progress(0.95, "Writing outputs...")
    # Markdown only: the JSON keeps Whisper's segments, with a speaker on each word.
    # Japanese and Chinese words can't be rejoined with spaces.
    md_segments = segments
    if identify_speakers and detected_lang not in ("ja", "zh"):
        md_segments = split_on_speaker_change(segments)
    md_text = build_markdown(md_segments, audio_path, detected_lang, identify_speakers)
    md_path = output_path / f"{stem}_{timestamp}.md"
    md_path.write_text(md_text, encoding="utf-8")

    json_path = None
    if include_json:
        # Words included: grader's "From a transcript file" uses them to time
        # sentences and to catch a change of voice inside a segment.
        json_data = build_json(segments, audio_path, detected_lang, identify_speakers, include_words=True)
        json_path = output_path / f"{stem}_{timestamp}.json"
        json_path.write_text(
            json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    progress(1.0, "Done!")
    return str(md_path), str(json_path) if json_path else None, md_text
