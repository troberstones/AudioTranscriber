# AudioTranscriber

Transcribe and diarize audio and video recordings into speaker-labeled markdown using [WhisperX](https://github.com/m-bain/whisperX) and [pyannote.audio](https://github.com/pyannote/pyannote-audio).

Supports a desktop GUI, a CLI for batch processing, and an optional web UI. Runs on macOS (Apple Silicon MLX or CPU) and Windows/Linux (CUDA or CPU).

## Features

- Accepts audio *and* video — `.mp4`, `.mov`, `.mkv`, `.m4a`, `.mp3`, `.wav` and anything else ffmpeg can read; the audio track is extracted automatically
- Speaker diarization — identifies and labels each speaker in the transcript
- Auto-detects number of speakers, or you can specify an exact count
- Two transcription backends: **MLX** (Apple Silicon GPU) and **faster-whisper** (CPU/CUDA)
- Outputs clean markdown and JSON for each recording
- Desktop GUI (Tkinter) and CLI for batch processing

## Requirements

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/)
- A free [HuggingFace token](https://huggingface.co/settings/tokens) with access to the pyannote models (see setup below)

## Setup

### macOS

```bash
./setup.sh
```

### Windows

```bat
setup.bat
```

Then configure your HuggingFace token:

```bash
cp .env.example .env   # macOS/Linux
copy .env.example .env  # Windows
```

Edit `.env` and paste your token:

```
HF_TOKEN=hf_your_token_here
```

**One-time model approval** — visit each link and click Agree:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

## Usage

### Desktop GUI

```bash
./run.sh        # macOS
run.bat         # Windows
```

On macOS you can also double-click `run.command` in Finder instead of using
the terminal (first launch: right-click it, choose **Open**, then confirm —
macOS blocks unsigned scripts on a plain double-click the first time).

Select an audio or video file, configure options, and click **Transcribe**. Drag a
file in from Finder or Voice Memos, or use **Browse…**. Untick **Identify speakers**
to transcribe only — that mode needs no HuggingFace token.

### CLI (batch)

```bash
./transcribeFiles meeting.m4a
./transcribeFiles screen_recording.mp4
./transcribeFiles *.mp4 *.m4a *.mp3
./transcribeFiles -m medium -s 3 interview.wav
./transcribeFiles --auto --min 2 --max 6 -o ~/transcripts *.mp4
```

**Key options:**

| Flag | Description |
|------|-------------|
| `-m`, `--model` | Whisper model size: `tiny` `base` `small` `medium` `large-v2` `large-v3` (default: `large-v2`) |
| `-s`, `--speakers` | Exact speaker count (skips auto-detection) |
| `--min` / `--max` | Speaker count hints for auto-detection |
| `-l`, `--language` | Language code e.g. `en`, `fr` (default: auto-detect) |
| `-o`, `--output-dir` | Output folder (default: same folder as input file) |
| `--backend` | `mlx` or `faster-whisper` |
| `--no-diarize` | Transcribe only — skip speaker detection. No HuggingFace token needed |
| `--no-json` | Skip JSON output, write markdown only |

Diarization is the slowest stage of the pipeline and the only one that needs a
HuggingFace token. If you just want the words, `--no-diarize` skips it:

```bash
./transcribeFiles --no-diarize lecture.mp4
```

The transcript is then plain timestamped paragraphs, with no speaker headings and
no `speakers` key in the JSON:

```markdown
`[00:00]` Hello everyone, thanks for joining the meeting today.
```

### Web UI (optional)

```bash
cp config.example.yaml config.yaml   # first time only — then add your HF token
./run_server.sh                      # macOS — serves on http://localhost:7860
```

Record in the browser, or drop in an audio or video file. Untick **Identify speakers**
to transcribe only, which also lifts the `hf_token` requirement in `config.yaml`.

## Output

Each input file produces:

- `filename_YYYYMMDD_HHMMSS.md` — speaker-labeled transcript in markdown
- `filename_YYYYMMDD_HHMMSS.json` — full structured output with timestamps

## Grader worker

`grader_worker.py` lets [grader](https://github.com/troberstones/grader) use this machine to
transcribe recorded class critiques and to draft feedback with the local Ollama model. It pulls
jobs from grader over HTTPS, so this machine needs no open port, and it runs the same way on
grader's own GPU server and on a Mac.

1. On the grader host, issue this machine a token: `npm run worker -- add <name>`.
2. Add a `grader:` section to `config.yaml` (see `config.example.yaml`) with grader's URL and the
   token. Speaker identification needs `hf_token` as well.
3. Check it: `venv/bin/python grader_worker.py --check`. This runs a self-test (on NVIDIA, a short
   CUDA transcription) and prints what the worker will offer grader.
4. Run it: `venv/bin/python grader_worker.py`. On the grader VM it runs as
   `grader-worker.service`, installed by grader's deploy.

Linux with an NVIDIA GPU: set up with `./setup-linux.sh` rather than `setup.sh`.

Recordings are downloaded for one job at a time into a temporary directory and deleted when the
job ends. Nothing is written to `outputs/`. Every prompt, and every check on a result, is
grader's; the worker only runs what it's given.

## License

MIT
