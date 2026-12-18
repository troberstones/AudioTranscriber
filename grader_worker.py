"""
Inference worker for grader (troberstones/grader).

Pulls jobs from grader and runs them here: transcription of uploaded critique
recordings (diarize.transcribe), and one-shot chat completions against the
local Ollama. The same script runs on the grader VM next to the app (its
GPU) and on a Mac pointed at grader's public URL; only config.yaml differs.
The worker pulls, so neither machine needs an inbound port.

The worker has no logic of its own: grader decides what to run, with which
prompt, and checks every result. See docs/critique-audio-grading.md in the
grader repo.

    python grader_worker.py                      # run until stopped
    python grader_worker.py --check              # self-test, print capabilities, exit
    python grader_worker.py --config other.yaml  # default: config.yaml beside this file

config.yaml:

    hf_token: "hf_..."                   # for speaker identification
    ollama:
      base_url: "http://localhost:11434"
    grader:
      url: "https://grader.example.byu.edu"   # or https://127.0.0.1:3000 on the VM
      worker_token: "..."                # from `npm run worker -- add <name>` on the grader host
      # verify_tls: false                # only allowed for a 127.0.0.1 / localhost url
      # ca_file: "/path/to/ca.pem"
      # whisper_model: "large-v3-turbo"
      # min_free_vram_gb: 12             # don't take transcription jobs while the GPU is busier than this

Recordings are downloaded to a temporary directory for the length of one job
and deleted when it ends, success or not. Nothing is written to outputs/.
"""

import hashlib
import ipaddress
import json
import logging
import os
import platform
import shutil
import signal
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv

log = logging.getLogger("grader_worker")

CONFIG_FILE = Path(__file__).with_name("config.yaml")
HEARTBEAT_S = 30  # also renews the current job's 5-minute lease
LONG_POLL_S = 25  # grader's lease route holds a request at most this long
VERSION = "1"


class Stop(Exception):
    """SIGTERM/SIGINT: hand the current job back and exit."""


class GraderGone(Exception):
    """Our lease on the job is gone (409/410): stop working on it."""


# ─── Config and transport ────────────────────────────────────────────────


def load_config(path: Path) -> dict:
    # HF_TOKEN may live in .env, as for the GUI.
    load_dotenv(Path(__file__).with_name(".env"))
    if not path.exists():
        sys.exit(f"{path} not found. Copy config.example.yaml and fill in the grader section.")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    g = cfg.get("grader") or {}
    url = str(g.get("url", "")).rstrip("/")
    token = str(g.get("worker_token", "")).strip()
    if not url or not token:
        sys.exit("config.yaml needs grader.url and grader.worker_token.")
    host = urlparse(url).hostname or ""
    loopback = host == "localhost" or _is_loopback(host)
    if urlparse(url).scheme != "https" and not loopback:
        sys.exit("grader.url must be https:// unless it's on this machine — the worker token would travel in the clear.")
    if g.get("verify_tls") is False and not loopback:
        sys.exit("grader.verify_tls: false is only allowed for a localhost grader.url.")
    return cfg


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Grader:
    def __init__(self, cfg: dict):
        g = cfg["grader"]
        self.url = str(g["url"]).rstrip("/")
        self.token = str(g["worker_token"]).strip()
        if g.get("verify_tls") is False:
            self.ctx = ssl.create_default_context()
            self.ctx.check_hostname = False
            self.ctx.verify_mode = ssl.CERT_NONE
        else:
            self.ctx = ssl.create_default_context(cafile=g.get("ca_file") or None)

    def _req(self, method: str, path: str, body: Any = None, timeout: float = 60):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "authorization": f"Bearer {self.token}",
                "content-type": "application/json",
                "user-agent": f"grader-worker/{VERSION}",
            },
        )
        return urllib.request.urlopen(req, timeout=timeout, context=self.ctx if self.url.startswith("https") else None)

    def post(self, path: str, body: Any, timeout: float = 60) -> Optional[dict]:
        try:
            with self._req("POST", path, body, timeout) as res:
                raw = res.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            if e.code in (409, 410):
                raise GraderGone(_error_text(e)) from e
            if e.code == 401:
                log.error("grader refused the worker token (revoked, or wrong grader.url?)")
            raise

    def download(self, path: str, dest: Path) -> str:
        """Streams to dest; returns the sha256 grader sent, to check against."""
        try:
            with self._req("GET", path, timeout=120) as res, open(dest, "wb") as out:
                expected = res.headers.get("x-audio-sha256", "")
                shutil.copyfileobj(res, out, length=1024 * 1024)
                return expected
        except urllib.error.HTTPError as e:
            if e.code in (409, 410):
                raise GraderGone(_error_text(e)) from e
            raise


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read()).get("error", str(e))
    except Exception:
        return str(e)


# ─── What this machine can do ────────────────────────────────────────────


class Machine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        g = cfg["grader"]
        self.whisper_model = g.get("whisper_model", "large-v3-turbo")
        self.min_free_vram = float(g.get("min_free_vram_gb", 12))
        self.hf_token = (cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
        if self.hf_token.startswith("hf_your"):
            self.hf_token = ""
        self.ollama_url = ((cfg.get("ollama") or {}).get("base_url") or "http://localhost:11434").rstrip("/")
        self.healthy = True
        self.detail = ""
        self.backend = None
        self.device = None

    def self_test(self, smoke: bool = True) -> None:
        """Catches a bad driver or wheel at start-up, so it shows in grader as
        "worker unhealthy" rather than as failed jobs."""
        problems = []
        if shutil.which("ffmpeg") is None:
            problems.append("ffmpeg is not on PATH")
        try:
            import diarize  # noqa: F401  (heavy: torch, whisperx)

            self.backend = "mlx" if diarize.MLX_AVAILABLE else "faster-whisper"
            whisper_device, _ = diarize.get_device()
            self.device = "mps" if self.backend == "mlx" else whisper_device
            if whisper_device == "cuda":
                import torch

                name = torch.cuda.get_device_name(0)
                cap = torch.cuda.get_device_capability(0)
                x = torch.ones(256, 256, device="cuda")
                torch.cuda.synchronize()
                assert float((x @ x).sum()) == 256 * 256 * 256
                log.info("CUDA: %s (sm_%d%d), torch %s, CUDA %s", name, cap[0], cap[1], torch.__version__, torch.version.cuda)
                if smoke:
                    self._smoke_transcribe()
        except Exception as e:  # anything here means transcription would fail
            problems.append(f"transcription self-test failed: {e}")
            self.backend = None
        if not self.hf_token:
            log.warning("no hf_token: this worker can transcribe but not identify speakers, so it won't take grader's critique jobs")
        self.healthy = not problems
        self.detail = "; ".join(problems)
        if problems:
            log.error("unhealthy: %s", self.detail)

    def _smoke_transcribe(self):
        """Two seconds of silence through faster-whisper on the GPU: proves
        CTranslate2 has kernels for this card (the 5090 needs a Blackwell build)."""
        import numpy as np
        import whisperx

        import diarize

        model = whisperx.load_model(self.whisper_model, "cuda", compute_type="float16")
        model.transcribe(np.zeros(32000, dtype=np.float32), batch_size=1)
        diarize._free(model)
        log.info("smoke test: faster-whisper %s on CUDA ok", self.whisper_model)

    def gpu_free_gb(self) -> Optional[float]:
        """Free GPU memory, counting what our own Ollama models hold as free:
        they're unloaded before a transcription starts (unload_chat_models)."""
        if self.device != "cuda":
            return None
        try:
            import torch

            free, _ = torch.cuda.mem_get_info()
        except Exception:
            return None
        try:
            import ollama

            free += sum(m.size_vram or 0 for m in ollama.Client(host=self.ollama_url).ps().models)
        except Exception:
            pass
        return free / 1024**3

    def unload_chat_models(self):
        """Whisper, pyannote and a 30B model fit in 32 GB together, but they
        don't need to share it: chat jobs reload the model when they resume.
        NVIDIA only; on a Mac the memory is shared with everything else anyway."""
        if self.device != "cuda":
            return
        try:
            import ollama

            client = ollama.Client(host=self.ollama_url)
            for m in client.ps().models:
                client.generate(model=m.model, prompt="", keep_alive=0)
                log.info("unloaded %s from the GPU for transcription", m.model)
        except Exception as e:
            log.debug("couldn't unload Ollama models: %s", e)

    def chat_models(self) -> dict:
        try:
            import ollama

            listing = ollama.Client(host=self.ollama_url).list()
            return {m.model: m.digest for m in listing.models if m.model and m.digest}
        except Exception as e:
            log.debug("ollama unavailable: %s", e)
            return {}

    def capabilities(self) -> dict:
        caps: dict = {}
        free = self.gpu_free_gb()
        if self.backend and (free is None or free >= self.min_free_vram):
            caps["transcribe"] = {
                "backend": self.backend,
                "device": self.device,
                "models": [self.whisper_model],
                "diarize": bool(self.hf_token),
            }
        elif self.backend:
            log.info("GPU has %.1f GB free (< %.0f): not taking transcription jobs for now", free, self.min_free_vram)
        models = self.chat_models()
        if models:
            caps["chat"] = {"models": models}
        return caps


# ─── Jobs ────────────────────────────────────────────────────────────────


class Worker:
    def __init__(self, cfg: dict):
        self.grader = Grader(cfg)
        self.machine = Machine(cfg)
        self.name = platform.node()
        self.current: Optional[int] = None
        self.lock = threading.Lock()
        self.stopping = threading.Event()

    def report(self) -> dict:
        return {"capabilities": self.machine.capabilities(), "healthy": self.machine.healthy, "detail": self.machine.detail}

    def heartbeat_loop(self):
        """Every 30 s: tell grader we're here, and keep the current job's lease alive
        while a long transcription step runs without reporting progress."""
        while not self.stopping.wait(HEARTBEAT_S):
            try:
                self.grader.post("/api/inference/heartbeat", self.report(), timeout=15)
            except Exception as e:
                log.warning("heartbeat failed: %s", e)
            with self.lock:
                job = self.current
            if job:
                try:
                    self.grader.post(f"/api/inference/jobs/{job}/progress", {}, timeout=15)
                except GraderGone:
                    log.warning("job %s: lease gone; it will be abandoned when the current step ends", job)
                except Exception as e:
                    log.warning("job %s: lease renewal failed: %s", job, e)

    def run(self):
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        log.info("polling %s", self.grader.url)
        backoff = 5
        while not self.stopping.is_set():
            try:
                job = self.grader.post(f"/api/inference/jobs/lease?wait={LONG_POLL_S}", self.report(), timeout=LONG_POLL_S + 15)
                backoff = 5
            except Stop:
                break
            except Exception as e:
                log.warning("lease request failed: %s; retrying in %ss", e, backoff)
                if self.stopping.wait(backoff):
                    break
                backoff = min(backoff * 2, 300)
                continue
            if job:
                self.run_job(job)

    def run_job(self, job: dict):
        job_id = job["id"]
        with self.lock:
            self.current = job_id
        started = time.time()
        log.info("job %s: %s", job_id, job["kind"])
        try:
            if job["kind"] == "transcribe":
                result = self.transcribe(job_id, job.get("payload") or {})
            elif job["kind"] == "chat":
                result = self.chat(job.get("payload") or {})
            else:
                raise ValueError(f"unknown job kind {job['kind']!r}")
            self.grader.post(
                f"/api/inference/jobs/{job_id}/result",
                {"result": result, "runtime_ms": int((time.time() - started) * 1000)},
                timeout=300,
            )
            log.info("job %s: done in %.0fs", job_id, time.time() - started)
        except GraderGone as e:
            log.warning("job %s: abandoned (%s)", job_id, e)
        except Stop:
            self._fail(job_id, "The worker was stopped; another try will follow.", retry=True)
            raise
        except Retryable as e:
            log.warning("job %s: %s (will retry)", job_id, e)
            self._fail(job_id, str(e), retry=True)
        except Exception as e:
            log.exception("job %s failed", job_id)
            self._fail(job_id, f"{type(e).__name__}: {e}", retry=False)
        finally:
            with self.lock:
                self.current = None

    def _fail(self, job_id: int, message: str, retry: bool):
        try:
            self.grader.post(f"/api/inference/jobs/{job_id}/error", {"error": message[:1000], "retry": retry}, timeout=30)
        except Exception as e:
            log.warning("job %s: couldn't report the failure: %s", job_id, e)

    # ── transcription ──

    def transcribe(self, job_id: int, payload: dict) -> dict:
        import diarize

        diarize_on = bool(payload.get("diarize", True))
        if diarize_on and not self.machine.hf_token:
            raise ValueError("this worker has no hf_token, so it can't identify speakers")
        ext = str(payload.get("ext") or ".m4a")
        if not ext.startswith(".") or "/" in ext or len(ext) > 6:
            raise ValueError(f"bad file extension {ext!r}")

        last = [0.0]

        def on_progress(frac: float, msg: str):
            if self.stopping.is_set():
                raise Stop()
            if time.time() - last[0] < 5 and frac < 1:
                return
            last[0] = time.time()
            self.grader.post(f"/api/inference/jobs/{job_id}/progress", {"progress": 0.05 + frac * 0.9, "message": msg.rstrip(".")}, timeout=15)

        # The recording exists here only for the length of this block.
        with tempfile.TemporaryDirectory(prefix="grader-job-") as tmp:
            audio = Path(tmp) / f"audio{ext}"
            self.grader.post(f"/api/inference/jobs/{job_id}/progress", {"progress": 0.01, "message": "Downloading recording"}, timeout=15)
            expected = self.grader.download(f"/api/inference/jobs/{job_id}/audio", audio)
            if expected:
                h = hashlib.sha256()
                with open(audio, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                if h.hexdigest() != expected:
                    raise Retryable("the downloaded recording didn't match its checksum")
            self.machine.unload_chat_models()
            try:
                segments, lang = diarize.transcribe(
                    str(audio),
                    hf_token=self.machine.hf_token or None,
                    model_size=self.machine.whisper_model,
                    backend=self.machine.backend,
                    min_speakers=payload.get("minSpeakers"),
                    max_speakers=payload.get("maxSpeakers"),
                    identify_speakers=diarize_on,
                    initial_prompt=payload.get("initialPrompt") or None,
                    language=payload.get("language") or None,
                    on_progress=on_progress,
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise Retryable("the GPU ran out of memory") from e
                raise
        data = diarize.build_json(segments, f"session-{payload.get('sessionId', job_id)}", lang, diarize_on, include_words=True)
        data["transcriber"] = {
            "backend": self.machine.backend,
            "model": self.machine.whisper_model,
            "device": self.machine.device,
            "version": _versions(),
            "worker": self.name,
        }
        return data

    # ── chat ──

    def chat(self, payload: dict) -> dict:
        import ollama

        client = ollama.Client(host=self.machine.ollama_url)
        model = payload["model"]
        try:
            res = client.chat(
                model=model,
                messages=payload["messages"],
                options=payload.get("options"),
                think=payload.get("think"),
                keep_alive=payload.get("keep_alive"),
                format=payload.get("format"),
            )
        except ollama.ResponseError as e:
            if e.status_code == 404:
                raise ValueError(f"{model} isn't installed here") from e
            raise Retryable(f"Ollama: {e.error}") from e
        except (ConnectionError, OSError) as e:
            raise Retryable(f"Ollama isn't reachable: {e}") from e
        digest = self.machine.chat_models().get(model)
        return {"text": res.message.content or "", "model": res.model or model, "digest": digest}


class Retryable(Exception):
    """Not the job's fault (GPU busy, Ollama restarting): grader requeues it."""


def _versions() -> str:
    from importlib.metadata import PackageNotFoundError, version

    out = ""
    for pkg in ("whisperx", "faster-whisper", "mlx-whisper", "pyannote.audio", "torch"):
        try:
            item = f"{pkg} {version(pkg)}"
        except PackageNotFoundError:
            continue
        if len(out) + len(item) + 2 > 80:  # grader keeps 80 characters
            break
        out = f"{out}, {item}" if out else item
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = sys.argv[1:]
    config = Path(args[args.index("--config") + 1]) if "--config" in args else CONFIG_FILE
    cfg = load_config(config)
    worker = Worker(cfg)
    worker.machine.self_test(smoke="--no-smoke" not in sys.argv)
    if "--check" in sys.argv:
        print(json.dumps(worker.report(), indent=2))
        try:
            worker.grader.post("/api/inference/heartbeat", worker.report(), timeout=15)
            print(f"grader at {worker.grader.url} accepted this worker's token.")
        except Exception as e:
            print(f"grader at {worker.grader.url}: {e}")
            sys.exit(1)
        return

    def stop(signum, _frame):
        log.info("stopping (signal %s)", signum)
        worker.stopping.set()
        with worker.lock:
            busy = worker.current is not None
        if busy:
            raise Stop()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        worker.run()
    except Stop:
        pass
    log.info("stopped")


if __name__ == "__main__":
    main()
