"""
Generate a structured meeting summary from a transcript using a local Ollama model.
Requires Ollama to be running: https://ollama.com

Long transcripts are summarized map-reduce style: each chunk is condensed to notes,
then the notes are merged into the final summary. Nothing is truncated.
"""

import re
from typing import Callable, Optional

import ollama

_PROMPT = """\
You are an expert meeting summarizer. Given the transcript below, write a structured \
summary in Markdown with exactly these sections:

## Overview
2-3 sentences covering the purpose and outcome of the meeting.

## Key Topics
Bullet list of the main subjects discussed.

## Decisions & Action Items
Bullet list of decisions made and tasks assigned. Note who is responsible where mentioned.

## Notable Points
Any important context, concerns, or quotes worth preserving.

Only state what the transcript supports. Do not guess names, owners, numbers or \
outcomes; if something is unclear or unattributed, say so or leave it out. The \
transcript is automatic speech recognition and may contain misheard words.

---

{transcript}
"""

_NOTES_PROMPT = """\
Below is part {n} of {total} of a meeting transcript. Write concise bullet-point notes \
covering: topics discussed, decisions made, action items (with owner if mentioned), and \
notable concerns or quotes. Do not write an introduction or conclusion; this part will \
be merged with notes from the other parts.

Only state what the transcript supports. Do not guess names, owners, numbers or \
outcomes; if something is unclear or unattributed, say so or leave it out. The \
transcript is automatic speech recognition and may contain misheard words.

---

{transcript}
"""

_MERGE_PROMPT = """\
Below are notes taken from consecutive parts of one meeting. Using them, write a \
structured summary in Markdown with exactly these sections:

## Overview
2-3 sentences covering the purpose and outcome of the meeting.

## Key Topics
Bullet list of the main subjects discussed, in the order they came up.

## Decisions & Action Items
Bullet list of decisions made and tasks assigned. Note who is responsible where mentioned.

## Notable Points
Any important context, concerns, or quotes worth preserving.

Merge duplicates, and keep every decision and action item. Give every part of the \
meeting proportionate attention, including the last parts. The "Part n of N" headings \
only show the order; do not mention them in the summary.

Only state what the notes support. Do not guess names, owners, numbers or \
outcomes; if something is unclear or unattributed, say so or leave it out. The \
notes come from an automatic speech recognition transcript and may contain misheard \
words.

---

{transcript}
"""

# ~4 chars per token: a 30k-char chunk is ~7.5k tokens, leaving room for the prompt
# and the reply inside _NUM_CTX. Ollama silently truncates input beyond num_ctx, so
# the context window is set explicitly rather than left at the server default.
_CHUNK_CHARS = 30_000
_NUM_CTX = 16_384


_TIMESTAMP = re.compile(r"`\[\d{1,2}:\d{2}(?::\d{2})?\]` ?")


def _clean(transcript: str) -> str:
    """
    Drop the per-segment [mm:ss] tags and blank lines. The summary doesn't use them,
    and on a long transcript they are around a fifth of the characters, which
    means fewer chunks and fewer model calls.
    """
    text = _TIMESTAMP.sub("", transcript)
    return re.sub(r"\n{2,}", "\n", text)


def _chunks(text: str, size: int) -> list[str]:
    """Split on line boundaries into pieces of at most ~size characters."""
    pieces: list[str] = []
    current: list[str] = []
    length = 0
    for line in text.splitlines(keepends=True):
        # A single oversized line (no newlines in the source) is split hard.
        while len(line) > size:
            if current:
                pieces.append("".join(current))
                current, length = [], 0
            pieces.append(line[:size])
            line = line[size:]
        if length + len(line) > size and current:
            pieces.append("".join(current))
            current, length = [], 0
        current.append(line)
        length += len(line)
    if current:
        pieces.append("".join(current))
    return pieces


def _join(notes: list[str]) -> str:
    return "\n\n".join(f"### Part {n} of {len(notes)}\n{t}" for n, t in enumerate(notes, 1))


def run(
    transcript: str,
    model: str = "qwen3.6:latest",
    base_url: str = "http://localhost:11434",
    on_progress: Optional[Callable[[str], None]] = None,
) -> str:
    client = ollama.Client(host=base_url)
    transcript = _clean(transcript)

    def ask(prompt: str) -> str:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"num_ctx": _NUM_CTX},
        )
        return response["message"]["content"]

    if len(transcript) <= _CHUNK_CHARS:
        return ask(_PROMPT.format(transcript=transcript))

    pieces = _chunks(transcript, _CHUNK_CHARS)
    notes: list[str] = []
    for n, piece in enumerate(pieces, 1):
        if on_progress:
            on_progress(f"Summarizing part {n} of {len(pieces)}...")
        notes.append(ask(_NOTES_PROMPT.format(n=n, total=len(pieces), transcript=piece)))

    # If the combined notes are themselves too long, condense them in rounds until
    # they fit in one context window.
    combined = _join(notes)
    while len(combined) > _CHUNK_CHARS:
        groups = _chunks(combined, _CHUNK_CHARS)
        if len(groups) >= len(notes):
            # Condensing is not shrinking the notes; stop rather than loop forever.
            combined = combined[:_CHUNK_CHARS]
            break
        if on_progress:
            on_progress("Condensing notes...")
        notes = [
            ask(_NOTES_PROMPT.format(n=i, total=len(groups), transcript=g))
            for i, g in enumerate(groups, 1)
        ]
        combined = _join(notes)

    if on_progress:
        on_progress("Writing final summary...")
    return ask(_MERGE_PROMPT.format(transcript=combined))
