"""
WisperX — Meeting Diarizer
Lightweight Tkinter desktop UI. Runs the pipeline directly in a background
thread (no web server), identical to the CLI tool.
"""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import torch
from dotenv import load_dotenv, set_key
from tkinterdnd2 import DND_FILES, TkinterDnD

ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(ENV_FILE)

# Remembered between launches. Gitignored by the *.json rule.
SETTINGS_FILE = Path(__file__).parent / "gui_settings.json"


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_setting(key: str, value: str):
    try:
        SETTINGS_FILE.write_text(
            json.dumps({**load_settings(), key: value}, indent=2), encoding="utf-8"
        )
    except OSError:
        pass  # forgetting a folder shouldn't stop a transcription


def existing_dir(path) -> str:
    """The folder if it still exists (a drive may be unplugged), else ""."""
    return path if path and Path(path).is_dir() else ""

IS_MACOS   = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"

# MLX is only available on Apple Silicon
def _mlx_available() -> bool:
    if not IS_MACOS:
        return False
    import importlib.util
    return importlib.util.find_spec("mlx_whisper") is not None

MLX_AVAILABLE = _mlx_available()


def open_path(path: str):
    """Open a file or folder in the system file manager / default app."""
    if IS_MACOS:
        subprocess.Popen(["open", path])
    elif IS_WINDOWS:
        os.startfile(path)
    else:
        subprocess.Popen(["xdg-open", path])

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"]
LANGUAGES = [
    "Auto", "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru",
    "zh", "ja", "ko", "ar", "hi", "tr", "sv", "da", "fi", "no",
]


def plain_text(markdown: str) -> str:
    """
    The words of a transcript built by diarize.build_markdown, for pasting into
    an AI: no title, metadata or timestamps. Speakers stay, as "NAME: words".
    """
    body = markdown.partition("\n## Transcript\n")[2]
    out, speaker = [], ""
    for line in body.splitlines():
        heading = re.fullmatch(r"\*\*(.+?)\*\* `\[[\d:]+\]`", line)
        if heading:
            speaker = f"{heading[1]}: "
            continue
        line = re.sub(r"^`\[[\d:]+\]` ", "", line).strip()
        if line:
            out.append(speaker + line)
            speaker = ""
    return "\n".join(out)


class WisperXApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("WisperX Meeting Diarizer")
        self.root.minsize(680, 700)
        self.root.resizable(True, True)

        # ── State variables ───────────────────────────────────────────────────
        self.audio_file    = tk.StringVar()
        self.hf_token      = tk.StringVar(value=os.getenv("HF_TOKEN", ""))
        self.backend       = tk.StringVar(value="mlx" if MLX_AVAILABLE else "faster-whisper")
        self.model         = tk.StringVar(value="large-v3-turbo")
        self.language      = tk.StringVar(value="Auto")
        self.vocabulary    = tk.StringVar()
        self.identify_speakers = tk.BooleanVar(value=True)
        self.auto_speakers = tk.BooleanVar(value=True)
        self.num_speakers  = tk.IntVar(value=2)
        self.min_speakers  = tk.IntVar(value=2)
        self.max_speakers  = tk.IntVar(value=10)
        self.include_json  = tk.BooleanVar(value=True)
        self.output_dir    = tk.StringVar(value=existing_dir(load_settings().get("output_dir")))

        self.result_md_path:   str | None = None
        self.result_json_path: str | None = None
        self.result_text = ""
        self._queue: queue.Queue = queue.Queue()

        self._build_ui()
        self._poll_queue()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        menubar = tk.Menu(self.root)
        settings_menu = tk.Menu(menubar, tearoff=False)
        settings_menu.add_command(label="HuggingFace Token…", command=self._token_dialog)
        menubar.add_cascade(label="Settings", menu=settings_menu)
        self.root.config(menu=menubar)
        if IS_MACOS:  # also the standard Preferences item (⌘,)
            self.root.createcommand("tk::mac::ShowPreferences", self._token_dialog)

        pad = {"padx": 10, "pady": 5}
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # ── Audio file ────────────────────────────────────────────────────────
        file_lf = ttk.LabelFrame(main, text="Audio / Video File", padding=6)
        file_lf.pack(fill=tk.X, **pad)

        self.file_entry = ttk.Entry(file_lf, textvariable=self.audio_file)
        self.file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(file_lf, text="Browse…", command=self._browse_file, width=9).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        # Drag a file in from Finder, Voice Memos, etc.
        for widget in (file_lf, self.file_entry):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._on_file_drop)

        # ── Settings ──────────────────────────────────────────────────────────
        settings_lf = ttk.LabelFrame(main, text="Settings", padding=6)
        settings_lf.pack(fill=tk.X, **pad)

        # Backend
        be_row = ttk.Frame(settings_lf)
        be_row.pack(fill=tk.X, pady=2)
        ttk.Label(be_row, text="Backend:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        if MLX_AVAILABLE:
            ttk.Radiobutton(
                be_row, text="Apple Silicon GPU (MLX)",
                variable=self.backend, value="mlx"
            ).pack(side=tk.LEFT)
        if torch.cuda.is_available():
            ttk.Radiobutton(
                be_row, text="CUDA GPU",
                variable=self.backend, value="faster-whisper"
            ).pack(side=tk.LEFT, padx=(0 if not MLX_AVAILABLE else 12, 0))
        ttk.Radiobutton(
            be_row, text="CPU (faster-whisper)",
            variable=self.backend, value="faster-whisper"
        ).pack(side=tk.LEFT, padx=(12, 0))

        # Model + Language
        ml_row = ttk.Frame(settings_lf)
        ml_row.pack(fill=tk.X, pady=2)
        ttk.Label(ml_row, text="Model:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        ttk.Combobox(
            ml_row, textvariable=self.model, values=WHISPER_MODELS,
            state="readonly", width=12
        ).pack(side=tk.LEFT)
        ttk.Label(ml_row, text="Language:", width=10).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Combobox(
            ml_row, textvariable=self.language, values=LANGUAGES,
            state="readonly", width=10
        ).pack(side=tk.LEFT)

        # Names + vocabulary, passed to Whisper as its prompt
        vocab_row = ttk.Frame(settings_lf)
        vocab_row.pack(fill=tk.X, pady=2)
        ttk.Label(vocab_row, text="Vocabulary:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        ttk.Entry(vocab_row, textvariable=self.vocabulary).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Label(
            settings_lf,
            text="Optional: names and unusual terms, separated by commas. Keep it short.",
            foreground="gray",
        ).pack(anchor=tk.W)

        # ── Speakers ──────────────────────────────────────────────────────────
        spk_lf = ttk.LabelFrame(main, text="Speakers", padding=6)
        spk_lf.pack(fill=tk.X, **pad)

        ttk.Checkbutton(
            spk_lf, text="Identify speakers (diarization)",
            variable=self.identify_speakers,
            command=self._toggle_diarize,
        ).pack(anchor="w")
        ttk.Label(
            spk_lf,
            text="Uncheck to transcribe only — much faster, no HuggingFace token needed.",
            foreground="gray",
        ).pack(anchor="w", pady=(0, 4))

        # Everything below is diarization-only, hidden wholesale when it is off.
        self.spk_options = ttk.Frame(spk_lf)
        self.spk_options.pack(fill=tk.X)

        mode_row = ttk.Frame(self.spk_options)
        mode_row.pack(fill=tk.X)
        ttk.Radiobutton(
            mode_row, text="Auto-detect",
            variable=self.auto_speakers, value=True,
            command=self._toggle_speaker_mode
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            mode_row, text="Fixed count",
            variable=self.auto_speakers, value=False,
            command=self._toggle_speaker_mode
        ).pack(side=tk.LEFT, padx=(16, 0))

        self.auto_spk_frame = ttk.Frame(self.spk_options)
        self.auto_spk_frame.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(self.auto_spk_frame, text="Min:").pack(side=tk.LEFT)
        ttk.Spinbox(
            self.auto_spk_frame, from_=0, to=20,
            textvariable=self.min_speakers, width=4
        ).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(self.auto_spk_frame, text="Max:").pack(side=tk.LEFT)
        ttk.Spinbox(
            self.auto_spk_frame, from_=0, to=50,
            textvariable=self.max_speakers, width=4
        ).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(
            self.auto_spk_frame, text="(0 = no hint)", foreground="gray"
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.fixed_spk_frame = ttk.Frame(self.spk_options)
        ttk.Label(self.fixed_spk_frame, text="Number of speakers:").pack(side=tk.LEFT)
        ttk.Spinbox(
            self.fixed_spk_frame, from_=1, to=50,
            textvariable=self.num_speakers, width=4
        ).pack(side=tk.LEFT, padx=(6, 0))

        # ── Output options ────────────────────────────────────────────────────
        out_lf = ttk.LabelFrame(main, text="Output", padding=6)
        out_lf.pack(fill=tk.X, **pad)

        ttk.Checkbutton(
            out_lf, text="Export JSON with timestamps",
            variable=self.include_json
        ).pack(anchor=tk.W)

        dir_row = ttk.Frame(out_lf)
        dir_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(dir_row, text="Output folder:", width=14, anchor=tk.W).pack(side=tk.LEFT)
        ttk.Entry(dir_row, textvariable=self.output_dir).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(dir_row, text="Browse…", command=self._browse_output, width=9).pack(
            side=tk.LEFT, padx=(6, 0)
        )
        ttk.Label(
            out_lf, text="Leave folder empty to save alongside the audio file.",
            foreground="gray"
        ).pack(anchor=tk.W, pady=(2, 0))

        # ── Run button ────────────────────────────────────────────────────────
        self.run_btn = ttk.Button(
            main, text="Transcribe & Diarize", command=self._run
        )
        self.run_btn.pack(fill=tk.X, padx=10, pady=(8, 4))

        # ── Progress ──────────────────────────────────────────────────────────
        prog_frame = ttk.Frame(main)
        prog_frame.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X)
        self.steps_var = tk.StringVar()
        ttk.Label(prog_frame, textvariable=self.steps_var).pack(anchor=tk.W, pady=(4, 0))
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(prog_frame, textvariable=self.status_var, foreground="gray").pack(
            anchor=tk.W, pady=(2, 0)
        )

        # ── Transcript output ─────────────────────────────────────────────────
        out_text_lf = ttk.LabelFrame(main, text="Transcript", padding=4)
        out_text_lf.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))
        self.transcript = scrolledtext.ScrolledText(
            out_text_lf, height=12, state="disabled",
            wrap=tk.WORD, font=("Menlo", 11)
        )
        self.transcript.pack(fill=tk.BOTH, expand=True)

        # ── Action buttons ────────────────────────────────────────────────────
        action_frame = ttk.Frame(main)
        action_frame.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.open_md_btn = ttk.Button(
            action_frame, text="Open Markdown",
            command=self._open_md, state="disabled"
        )
        self.open_md_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.copy_btn = ttk.Button(
            action_frame, text="Copy for AI",
            command=self._copy_text, state="disabled"
        )
        self.copy_btn.pack(side=tk.RIGHT)
        self.open_json_btn = ttk.Button(
            action_frame, text="Open JSON",
            command=self._open_json, state="disabled"
        )
        self.open_json_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.open_folder_btn = ttk.Button(
            action_frame, text="Open Output Folder",
            command=self._open_folder, state="disabled"
        )
        self.open_folder_btn.pack(side=tk.LEFT)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _token_dialog(self):
        """Edit the HuggingFace token; Save keeps it in .env."""
        win = tk.Toplevel(self.root)
        win.title("HuggingFace Token")
        win.transient(self.root)
        win.resizable(False, False)
        body = ttk.Frame(win, padding=14)
        body.pack()
        ttk.Label(body, text="Needed only to identify speakers.").pack(anchor=tk.W)

        value = tk.StringVar(value=self.hf_token.get())
        entry = ttk.Entry(body, textvariable=value, show="•", width=46)
        entry.pack(fill=tk.X, pady=8)

        def save(_event=None):
            token = value.get().strip()
            try:
                set_key(ENV_FILE, "HF_TOKEN", token)
            except OSError as exc:
                messagebox.showerror("Could Not Save", str(exc), parent=win)
                return
            self.hf_token.set(token)
            win.destroy()

        row = ttk.Frame(body)
        row.pack(fill=tk.X)
        ttk.Button(
            row, text="Get a token…",
            command=lambda: open_path("https://huggingface.co/settings/tokens"),
        ).pack(side=tk.LEFT)
        ttk.Button(row, text="Save", command=save).pack(side=tk.RIGHT)
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side=tk.RIGHT, padx=(0, 6))
        win.bind("<Return>", save)
        win.bind("<Escape>", lambda _event: win.destroy())
        entry.focus_set()
        win.grab_set()

    def _toggle_diarize(self):
        if self.identify_speakers.get():
            self.spk_options.pack(fill=tk.X)
        else:
            self.spk_options.pack_forget()

    def _toggle_speaker_mode(self):
        if self.auto_speakers.get():
            self.fixed_spk_frame.pack_forget()
            self.auto_spk_frame.pack(fill=tk.X, pady=(4, 0))
        else:
            self.auto_spk_frame.pack_forget()
            self.fixed_spk_frame.pack(fill=tk.X, pady=(4, 0))

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select Audio / Video File",
            initialdir=existing_dir(load_settings().get("input_dir")) or None,
            filetypes=[
                ("Audio/Video", "*.m4a *.mp3 *.wav *.mp4 *.m4v *.mov *.mkv *.avi *.webm *.aac *.ogg *.flac *.wma"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.audio_file.set(path)
            save_setting("input_dir", str(Path(path).parent))

    def _on_file_drop(self, event):
        paths = self.root.tk.splitlist(event.data)
        if paths:
            self.audio_file.set(paths[0])

    def _browse_output(self):
        path = filedialog.askdirectory(
            title="Select Output Folder",
            initialdir=existing_dir(self.output_dir.get().strip()) or None,
        )
        if path:
            self.output_dir.set(path)
            save_setting("output_dir", path)

    def _set_transcript(self, text: str):
        self.transcript.config(state="normal")
        self.transcript.delete("1.0", tk.END)
        self.transcript.insert("1.0", text)
        self.transcript.config(state="disabled")

    def _append_transcript(self, text: str):
        at_end = self.transcript.yview()[1] >= 0.999  # don't yank a reader back down
        self.transcript.config(state="normal")
        self.transcript.insert(tk.END, text)
        self.transcript.config(state="disabled")
        if at_end:
            self.transcript.see(tk.END)

    def _show_steps(self, frac: float):
        marks, current = [], True
        for name, done_at in self.steps:
            if frac >= done_at:
                marks.append(f"✓ {name}")
            else:
                marks.append(f"{'▶' if current else '○'} {name}")
                current = False
        self.steps_var.set("    ".join(marks))

    def _copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.result_text)
        self.root.update()  # hand it to the system now
        self.status_var.set("Copied the words, without timestamps or details.")

    def _open_md(self):
        if self.result_md_path:
            open_path(self.result_md_path)

    def _open_json(self):
        if self.result_json_path:
            open_path(self.result_json_path)

    def _open_folder(self):
        if self.result_md_path:
            open_path(str(Path(self.result_md_path).parent))

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _run(self):
        audio = self.audio_file.get().strip()
        if not audio:
            messagebox.showerror("Missing File", "Please select an audio file.")
            return
        if not Path(audio).exists():
            messagebox.showerror("File Not Found", f"Cannot find:\n{audio}")
            return

        identify_speakers = self.identify_speakers.get()
        token = self.hf_token.get().strip()
        if identify_speakers and not token:
            messagebox.showinfo(
                "Token Needed",
                "Identifying speakers needs a HuggingFace token.\n"
                "Enter it in the next window, or untick “Identify speakers”.",
            )
            self._token_dialog()
            return

        # Reset UI state
        self.run_btn.config(state="disabled")
        self.open_md_btn.config(state="disabled")
        self.copy_btn.config(state="disabled")
        self.open_json_btn.config(state="disabled")
        self.open_folder_btn.config(state="disabled")
        self.progress["value"] = 0
        self.status_var.set("Starting…")
        self.result_md_path = None
        self.result_json_path = None
        self._set_transcript("")

        # Also remembers a folder typed by hand, or a cleared field.
        save_setting("output_dir", self.output_dir.get().strip())
        output_dir = self.output_dir.get().strip() or str(Path(audio).parent)

        # Speaker counts only mean anything when diarizing.
        speaker_kwargs: dict = {}
        if identify_speakers:
            if not self.auto_speakers.get():
                speaker_kwargs["num_speakers"] = self.num_speakers.get()
            else:
                mn = self.min_speakers.get()
                mx = self.max_speakers.get()
                if mn > 0:
                    speaker_kwargs["min_speakers"] = mn
                if mx > 0:
                    speaker_kwargs["max_speakers"] = mx

        q = self._queue

        # (name, fraction of the progress bar at which the step is over)
        self.steps = [("Read audio", 0.05), ("Transcribe", 0.50), ("Time words", 0.60)]
        if identify_speakers:
            self.steps.append(("Identify speakers", 0.95))
        self.steps.append(("Save", 1.0))
        self._show_steps(0)

        def on_progress(frac: float, msg: str):
            q.put(("progress", frac, msg))

        def on_text(line: str):
            q.put(("text", line))

        # Read every Tk variable here, on the main thread — the worker must not
        # touch Tk at all, it only ever puts to the queue.
        backend = self.backend.get()
        model_size = self.model.get()
        language = None if self.language.get() == "Auto" else self.language.get()
        initial_prompt = self.vocabulary.get().strip() or None
        include_json = self.include_json.get()

        def worker():
            try:
                import diarize
                md_path, json_path, md_text = diarize.run(
                    audio_path=audio,
                    hf_token=token,
                    backend=backend,
                    model_size=model_size,
                    language=language,
                    initial_prompt=initial_prompt,
                    identify_speakers=identify_speakers,
                    include_json=include_json,
                    output_dir=output_dir,
                    on_progress=on_progress,
                    on_text=on_text,
                    **speaker_kwargs,
                )
                q.put(("done", md_path, json_path, md_text))
            except Exception as exc:
                q.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self):
        """Drain the queue on the main thread every 200 ms."""
        try:
            while True:
                item = self._queue.get_nowait()
                kind = item[0]

                if kind == "progress":
                    _, frac, msg = item
                    self.progress["value"] = int(frac * 100)
                    self.status_var.set(msg)
                    self._show_steps(frac)

                elif kind == "text":
                    self._append_transcript(item[1] + "\n")

                elif kind == "done":
                    _, md_path, json_path, md_text = item
                    self.result_md_path = md_path
                    self.result_json_path = json_path
                    self.progress["value"] = 100
                    self.status_var.set("Complete!")
                    self._set_transcript(md_text)
                    self.result_text = plain_text(md_text)
                    self.copy_btn.config(state="normal" if self.result_text else "disabled")
                    self.run_btn.config(state="normal")
                    self.open_md_btn.config(state="normal")
                    self.open_folder_btn.config(state="normal")
                    if json_path:
                        self.open_json_btn.config(state="normal")

                elif kind == "error":
                    _, msg = item
                    self.progress["value"] = 0
                    self.status_var.set("Failed.")
                    self.run_btn.config(state="normal")
                    messagebox.showerror("Pipeline Error", msg)

        except queue.Empty:
            pass

        self.root.after(200, self._poll_queue)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = TkinterDnD.Tk()
    # Without this the Dock shows Python's icon while the app is running.
    icon = tk.PhotoImage(file=str(Path(__file__).parent / "assets" / "icon.png"))
    root.iconphoto(True, icon)
    app = WisperXApp(root)
    root.mainloop()
