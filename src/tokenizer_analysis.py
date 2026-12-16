"""Count the complete, untruncated Qwen conversation. No model imports."""

import os
import urllib.request
from itertools import batched

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .bio_conversion import entities, spans
from .common import INSTRUCTION, I, Path, digest, js, read, rows, save, sha

os.environ.setdefault("RAYON_NUM_THREADS", "5")


def messages(sentence, answer):
    return {
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": sentence},
            {"role": "assistant", "content": js({"entities": answer})},
        ]
    }


class Counter:
    def __init__(self, c):
        for filename, expected in c["tokenizer_hashes"].items():
            path = Path(".cache") / filename
            if not path.exists() or sha(path) != expected:
                url = f"https://huggingface.co/{c['tokenizer']}/resolve/{c['revision']}/{filename}"
                with urllib.request.urlopen(url, timeout=90) as f:
                    payload = f.read()
                import hashlib

                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("Tokenizer checksum mismatch")
                path.write_bytes(payload)
        self.tok = Tokenizer.from_file(".cache/tokenizer.json")
        self.tok.no_truncation()
        self.tok.no_padding()
        template = read(Path(".cache/tokenizer_config.json"))["chat_template"]
        self.template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True
        ).from_string(template)

    def render(self, m):
        return self.template.render(**m, tools=None, add_generation_prompt=False)

    def lengths(self, texts):
        return [
            len(e.ids)
            for e in self.tok.encode_batch_fast(texts, add_special_tokens=False)
        ]


def tokenize(c, force=False):
    counter = Counter(c)
    fingerprint = digest(
        js(c)
        + INSTRUCTION
        + "".join(
            sha(Path("src") / f)
            for f in ("common.py", "bio_conversion.py", "tokenizer_analysis.py")
        )
    )
    marker = I / "lengths.json"
    if not force and marker.exists():
        meta = read(marker)
        if meta["fingerprint"] == fingerprint and all(
            (I / f).exists() and sha(I / f) == h for f, h in meta["files"].items()
        ):
            return
    files = {}
    for split in ("validation", "train"):
        data = []
        for batch in batched(rows(split, "tokenize"), 512):
            sentence = []
            chat = []
            for i, w, a in batch:
                text = " ".join(w)
                if "<|im_" in text:
                    raise ValueError(f"Control string in {split} {i}")
                sentence.append(text)
                # Equivalent to repairing orphan starts, without changing the raw arrays.
                chat.append(
                    counter.render(
                        messages(text, entities(spans(w, a, read_chunks=True)))
                    )
                )
            data.extend(
                zip(counter.lengths(sentence), counter.lengths(chat), strict=True)
            )
        path = I / f"{split}_lengths.npy"
        np.save(path, np.array(data, dtype=np.int32))
        files[path.name] = sha(path)
    save(marker, dict(fingerprint=fingerprint, files=files))
