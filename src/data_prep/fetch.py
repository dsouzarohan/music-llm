"""Download GigaMIDI from the Hugging Face Hub at a pinned revision, then verify it.

    uv run python -m src.data_prep.fetch                       # v2.0.0 shards + metadata
    uv run python -m src.data_prep.fetch --include 'v2.0.0/validation/00000.parquet'
    uv run python -m src.data_prep.fetch --verify-only --sha256

Downloads are resumable: huggingface_hub keeps partial files under
<out>/.cache/huggingface/ and continues them on the next run. Verification compares every
selected file's size (and optionally its LFS sha256) with the Hub listing for the same
revision, and adds them to <out>/fetch.json on success (earlier entries at the same revision are kept).
"""

import argparse
import fnmatch
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ID = "Metacreation/GigaMIDI"
REVISION = "5de331cc8c268f5ccc387731239cfc9cd0a6e17f"
DEFAULT_OUT = Path("data/raw/gigamidi")
DEFAULT_INCLUDE = [
    "v2.0.0/*/*.parquet",
    "Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv",
    "README.md",
    "Data Source Links for the GigaMIDI Dataset - Sheet1.pdf",
]


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    sha256: str | None


def list_remote(revision: str) -> list[RemoteFile]:
    """Every file in the repo at `revision`, with size and LFS sha256 where the Hub has one."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(REPO_ID, revision=revision, files_metadata=True)
    return [
        RemoteFile(s.rfilename, s.size or 0, s.lfs.sha256 if s.lfs else None)
        for s in info.siblings
    ]


def select(files: list[RemoteFile], patterns: list[str]) -> list[RemoteFile]:
    """Files whose repo path matches any glob in `patterns` (`*` also matches `/`)."""
    return [f for f in files if any(fnmatch.fnmatch(f.path, p) for p in patterns)]


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(out: Path, expected: list[RemoteFile], check_sha256: bool = False) -> list[str]:
    """Problems found comparing `out` with `expected`; an empty list means it matches."""
    problems = []
    for f in expected:
        local = out / f.path
        if not local.is_file():
            problems.append(f"missing: {f.path}")
            continue
        size = local.stat().st_size
        if size != f.size:
            problems.append(f"size: {f.path} is {size} bytes, Hub says {f.size}")
            continue
        if check_sha256 and f.sha256 and sha256_of(local) != f.sha256:
            problems.append(f"sha256: {f.path} does not match the Hub")
    return problems


def download(out: Path, patterns: list[str], revision: str, workers: int) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=out,
        allow_patterns=patterns,
        max_workers=workers,
    )


def write_record(out: Path, revision: str, files: list[RemoteFile], sha256: bool) -> None:
    """Add the verified `files` to <out>/fetch.json, keeping entries from earlier runs at the same revision."""
    path = out / "fetch.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    entries = {f["path"]: f for f in old.get("files", [])} if old.get("revision") == revision else {}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for f in files:
        entries[f.path] = {"path": f.path, "size": f.size, "sha256": f.sha256,
                           "sha256_checked": sha256, "verified_at": now}
    record = {
        "repo_id": REPO_ID,
        "revision": revision,
        "total_bytes": sum(f["size"] for f in entries.values()),
        "files": sorted(entries.values(), key=lambda f: f["path"]),
    }
    tmp = out / "fetch.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out / "fetch.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--include", action="append", help="repo-path glob; repeatable; replaces the default set")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify-only", action="store_true", help="skip the download, only verify")
    p.add_argument("--sha256", action="store_true", help="also check LFS sha256 (reads every byte)")
    p.add_argument("--list", action="store_true", help="print the selected files and sizes, then exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    patterns = args.include or DEFAULT_INCLUDE
    files = select(list_remote(args.revision), patterns)
    if not files:
        print(f"no files at {args.revision[:8]} match {patterns}", file=sys.stderr)
        return 2
    total_gb = sum(f.size for f in files) / 1e9
    print(f"{len(files)} files, {total_gb:.2f} GB at revision {args.revision[:8]}")
    if args.list:
        for f in files:
            print(f"{f.size:>14,}  {f.path}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        download(args.out, [f.path for f in files], args.revision, args.workers)

    problems = verify(args.out, files, args.sha256)
    if problems:
        print("verification failed:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    write_record(args.out, args.revision, files, args.sha256)
    print(f"verified {len(files)} files -> {args.out / 'fetch.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
