# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the app

```bash
# Desktop GUI (primary)
open -a AudioTranscriber    # macOS; installed by ./make_app.sh
./run.sh                    # macOS, with output in the terminal
run.bat                     # Windows

# CLI batch processing
./transcribeFiles meeting.m4a
python transcribe_files.py meeting.m4a   # equivalent
```

Setup (first time):
```bash
./setup.sh        # macOS — creates venv, installs deps
setup.bat         # Windows — installs CUDA PyTorch by default
cp .env.example .env   # then set HF_TOKEN=hf_...
```

The only tests are the worker's (`venv/bin/python -m unittest test_grader_worker`). There is no linter configuration.

## Architecture

`diarize.py` is the sole pipeline module. Both front-ends call `diarize.run()`. `grader_worker.py` (pulls jobs from the grader app; configured by `config.yaml`) calls `diarize.transcribe()` and `build_json()`; its tests are `python -m unittest test_grader_worker`.

```
diarize.run()          ← single entry point for the full pipeline
    ├── gui.py         Tkinter desktop app (primary UI)
    └── transcribe_files.py   CLI, batch-capable
```

### Pipeline steps inside `diarize.run()`

0. **Decode** — `diarize.load_audio()` shells out to ffmpeg once, producing a 16 kHz mono float32 array. This is what makes video containers (`.mp4`, `.mov`, `.mkv`, …) valid inputs everywhere: the audio track is demuxed transparently. Every later stage takes the *array*, never the path, so a large video is decoded exactly once.
1. **Transcribe** — MLX (`mlx_whisper.transcribe`) or faster-whisper (`whisperx.load_model`)
2. **Align** — `whisperx.align` (always CPU; ctranslate2 doesn't support MPS)
3. **Diarize** — `pyannote DiarizationPipeline` (uses MPS on macOS, CUDA on Windows/Linux)
4. **Assign speakers** — `assign_word_speakers`
5. **Write outputs** — `build_markdown()` + `build_json()` → `{stem}_{YYYYMMDD_HHMMSS}.md/.json`

The `on_progress(frac: float, msg: str)` callback and `on_text(line: str)` (live transcript lines, used by the GUI) are the only communication channels from the pipeline back to any front-end. The front-ends implement it differently (queue, print).

### Device handling

There is an intentional split: faster-whisper/whisperx alignment always runs on CPU because ctranslate2 cannot use MPS. Pyannote diarization uses MPS (macOS) or CUDA (Windows/Linux). MLX manages its own device internally. `get_device()` in `diarize.py` encodes this logic and returns `(whisper_device, pyannote_device)`.

### Backend detection

Each front-end independently checks for MLX availability at import time using `importlib.util.find_spec("mlx_whisper")` and `sys.platform == "darwin"`. This pattern is duplicated across `diarize.py`, `gui.py`, and `transcribe_files.py` by design — each module is independently importable.

### GUI threading model (`gui.py`)

The Tkinter app runs the pipeline in a `daemon=True` background thread. Progress and results are passed back via a `queue.Queue`. The main thread drains the queue every 200 ms via `root.after(200, self._poll_queue)`. Never call Tkinter widgets directly from the worker thread.

### Output files

Outputs are written next to the input file by default, or to the directory specified by `--output-dir` (CLI) / the output folder field (GUI). Files are never overwritten — the timestamp suffix guarantees uniqueness.

## Key constraints

- `identify_speakers=False` (CLI: `--no-diarize`) skips pipeline steps 3–4. It is the only mode that runs without an `HF_TOKEN`, so the token check in `run()` is conditional on it. `build_markdown()`/`build_json()` take the same flag and drop the speaker summary, speaker headings and `speakers` key accordingly. Both front-ends expose it: `--no-diarize` (CLI), the "Identify speakers" checkbox (GUI). Each hides or ignores its speaker-count controls when it is off, and each makes its own token check conditional on it.
- **ffmpeg** must be on PATH. It is the only decoder — without it nothing transcribes, video or not. `diarize.load_audio()` checks for it up front and raises an install hint rather than letting the failure surface as a subprocess error.
- **HF_TOKEN** is required at runtime for pyannote diarization. It's read from `.env` via `python-dotenv`. The `.env` file is gitignored.
- MLX backend requires macOS + Apple Silicon + `mlx-whisper` installed. faster-whisper works everywhere.
- The `transcribeFiles` file (no extension) is the installed CLI executable — it is the same code as `transcribe_files.py`.
- `*.md` and `*.json` output files are gitignored at the repo root. Add `!FILENAME.md` exceptions in `.gitignore` for any markdown docs that should be tracked.
