"""Identifies the token corpus a run trains and validates on.

Fingerprints hash file names and contents, so a rebuilt or re-tokenized corpus gets new ids even
when the folder names stay the same. Two runs' val losses are comparable only when their
`val_set` ids match.
"""

import hashlib
import json
from pathlib import Path

ID_LEN = 12


def fingerprint(files):
    """Short sha256 over the files' names and contents, in sorted name order."""
    h = hashlib.sha256()
    for path in sorted(Path(p) for p in files):
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:ID_LEN]


def corpus_info(data_root, train_files, val_files):
    """`train_set`, `val_set` and `tokenizer` fingerprints, plus the build record
    (`tokenized/config/corpus.json`, or None for corpora built before records existed)."""
    config_dir = Path(data_root) / "tokenized" / "config"
    tokenizer = config_dir / "tokenizer.json"
    record = config_dir / "corpus.json"
    return {
        "train_set": fingerprint(train_files),
        "val_set": fingerprint(val_files),
        "tokenizer": fingerprint([tokenizer]) if tokenizer.exists() else None,
        "record": json.loads(record.read_text()) if record.exists() else None,
    }


def describe(info):
    """One line for the training log."""
    rec = info["record"]
    built = (f"built at {(rec.get('git_commit') or '?')[:7]}, seed {rec.get('seed')}, vocab {rec.get('vocab_size')}"
             if rec else "no build record")
    return f"Corpus: val set {info['val_set']}, train set {info['train_set']}, tokenizer {info['tokenizer']} ({built})"
