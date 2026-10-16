"""
Tests grader_worker.py against a stand-in grader that follows the contract of
grader's /api/inference routes (src/app/api/inference in the grader repo):
bearer auth, 204 when there's no job, 409 once a lease is gone. Transcription
and Ollama are stubbed, so this runs in seconds and needs no GPU.

    venv/bin/python -m unittest test_grader_worker
"""

import hashlib
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import diarize
import grader_worker

TOKEN = "test-token"
AUDIO = b"not really audio"


class FakeGrader:
    def __init__(self):
        self.jobs = []  # offered in order
        self.calls = []  # (method, path, body)
        self.gone = set()  # job ids whose lease is gone
        self.sha = hashlib.sha256(AUDIO).hexdigest()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body=None):
                raw = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                outer.calls.append(("GET", self.path, None))
                if self.headers.get("authorization") != f"Bearer {TOKEN}":
                    return self._send(401, {"error": "Unknown or revoked worker token."})
                job_id = int(self.path.split("/")[4])
                if job_id in outer.gone:
                    return self._send(409, {"error": "This job is no longer leased to you."})
                self.send_response(200)
                self.send_header("content-length", str(len(AUDIO)))
                self.send_header("x-audio-sha256", outer.sha)
                self.end_headers()
                self.wfile.write(AUDIO)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"null")
                outer.calls.append(("POST", self.path, body))
                if self.headers.get("authorization") != f"Bearer {TOKEN}":
                    return self._send(401, {"error": "Unknown or revoked worker token."})
                if self.path.startswith("/api/inference/jobs/lease"):
                    return self._send(200, outer.jobs.pop(0)) if outer.jobs else self._send(204)
                if self.path == "/api/inference/heartbeat":
                    return self._send(200, {"ok": True})
                job_id = int(self.path.split("/")[4])
                if job_id in outer.gone:
                    return self._send(409, {"error": "This job is no longer leased to you."})
                return self._send(200, {"ok": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def posts(self, suffix):
        return [b for m, p, b in self.calls if m == "POST" and p.endswith(suffix)]


def make_worker(grader: FakeGrader) -> grader_worker.Worker:
    cfg = {"hf_token": "hf_test", "grader": {"url": grader.url, "worker_token": TOKEN}}
    w = grader_worker.Worker(cfg)
    w.machine.backend, w.machine.device = "faster-whisper", "cpu"
    return w


SEGMENTS = [
    {
        "speaker": "SPEAKER_00",
        "start": 0.0,
        "end": 2.0,
        "text": "Okay, Kelly.",
        "words": [
            {"word": "Okay,", "start": 0.0, "end": 0.4, "score": 0.9, "speaker": "SPEAKER_00"},
            {"word": "Kelly.", "start": 0.5, "end": 1.0, "score": 0.8, "speaker": "SPEAKER_00"},
        ],
    },
    {"speaker": "SPEAKER_01", "start": 2.0, "end": 3.5, "text": "Thanks.", "words": [{"word": "Thanks."}]},
]


class TranscribeJob(unittest.TestCase):
    def setUp(self):
        self.g = FakeGrader()
        self.w = make_worker(self.g)
        self.seen_audio = []

        def fake_transcribe(path, **kw):
            self.seen_audio.append((Path(path), Path(path).read_bytes(), kw))
            kw["on_progress"](0.5, "Running speaker diarization...")
            return SEGMENTS, "en"

        patcher = mock.patch.object(diarize, "transcribe", side_effect=fake_transcribe)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.g.server.shutdown)

    def job(self, **payload):
        return {"id": 7, "kind": "transcribe", "payload": {"sessionId": 3, "ext": ".m4a", "diarize": True, "minSpeakers": 2, "initialPrompt": "Students: Kelly.", **payload}}

    def test_downloads_transcribes_and_posts_words(self):
        self.w.run_job(self.job())
        path, data, kw = self.seen_audio[0]
        self.assertEqual(data, AUDIO)
        self.assertEqual(kw["initial_prompt"], "Students: Kelly.")
        self.assertEqual(kw["min_speakers"], 2)
        self.assertTrue(kw["identify_speakers"])
        self.assertFalse(path.exists(), "the recording is deleted when the job ends")

        [posted] = self.g.posts("/7/result")
        result = posted["result"]
        self.assertEqual(result["speakers"], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(
            result["segments"][0]["words"],
            [
                {"word": "Okay,", "start": 0.0, "end": 0.4, "speaker": "SPEAKER_00"},
                {"word": "Kelly.", "start": 0.5, "end": 1.0, "speaker": "SPEAKER_00"},
            ],
        )
        self.assertEqual(result["segments"][1]["words"], [{"word": "Thanks.", "start": None, "end": None}])
        self.assertEqual(result["transcriber"]["backend"], "faster-whisper")
        self.assertIn("message", self.g.posts("/7/progress")[-1])
        self.assertEqual(self.g.posts("/7/error"), [])

    def test_a_bad_checksum_is_handed_back_for_another_try(self):
        self.g.sha = "0" * 64
        self.w.run_job(self.job())
        self.assertEqual(self.seen_audio, [])
        [err] = self.g.posts("/7/error")
        self.assertTrue(err["retry"])

    def test_a_lost_lease_abandons_the_job_quietly(self):
        self.g.gone.add(7)
        self.w.run_job(self.job())
        self.assertEqual(self.g.posts("/7/result"), [])
        self.assertEqual(self.g.posts("/7/error"), [])

    def test_no_hf_token_fails_a_diarized_job_without_retry(self):
        self.w.machine.hf_token = ""
        self.w.run_job(self.job())
        [err] = self.g.posts("/7/error")
        self.assertFalse(err["retry"])
        self.assertIn("hf_token", err["error"])

    def test_refuses_an_odd_extension(self):
        self.w.run_job(self.job(ext="/../../etc"))
        [err] = self.g.posts("/7/error")
        self.assertIn("extension", err["error"])


class ChatJob(unittest.TestCase):
    def test_passes_the_request_through_to_ollama(self):
        g = FakeGrader()
        self.addCleanup(g.server.shutdown)
        w = make_worker(g)
        client = mock.MagicMock()
        client.chat.return_value = mock.Mock(message=mock.Mock(content="Nice wood."), model="qwen3.6:latest")
        client.list.return_value = mock.Mock(models=[mock.Mock(model="qwen3.6:latest", digest="sha256:abc")])
        payload = {"model": "qwen3.6:latest", "messages": [{"role": "user", "content": "x"}], "options": {"temperature": 0}, "think": False, "keep_alive": "10m"}
        with mock.patch("ollama.Client", return_value=client):
            w.run_job({"id": 9, "kind": "chat", "payload": payload})
        self.assertEqual(client.chat.call_args.kwargs["messages"], payload["messages"])
        self.assertEqual(client.chat.call_args.kwargs["think"], False)
        [posted] = g.posts("/9/result")
        self.assertEqual(posted["result"], {"text": "Nice wood.", "model": "qwen3.6:latest", "digest": "sha256:abc"})


class Config(unittest.TestCase):
    def test_refuses_plain_http_or_unverified_tls_to_another_machine(self):
        import tempfile

        for grader in ({"url": "http://grader.example.edu", "worker_token": "t"}, {"url": "https://grader.example.edu", "worker_token": "t", "verify_tls": False}):
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
                json.dump({"grader": grader}, f)
            with self.assertRaises(SystemExit):
                grader_worker.load_config(Path(f.name))

    def test_allows_them_on_this_machine(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            json.dump({"grader": {"url": "https://127.0.0.1:3000", "worker_token": "t", "verify_tls": False}}, f)
        self.assertEqual(grader_worker.load_config(Path(f.name))["grader"]["verify_tls"], False)


if __name__ == "__main__":
    unittest.main()
