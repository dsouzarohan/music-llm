"""Build the per-track manifest of GigaMIDI: one Parquet per input shard, one row per track.

    uv run python -m src.data_prep.manifest                              # every shard
    uv run python -m src.data_prep.manifest --shards 'validation/00000' --limit 2000

Each input shard `<raw>/<split>/<name>.parquet` becomes `<out>/<split>/<name>.parquet` plus a
`<name>.done.json` marker. Rows are in completion order, not sorted. A rerun skips shards that have a marker, so an interrupted build
resumes at the first unfinished shard. Files are parsed with symusic in worker processes; a
file that crashes or hangs a worker becomes a `crash` / `timeout` row and the worker is
replaced. Files that can't be measured get one row with `track_index = -1` and their status.

Statuses: ok, empty (no notes), too_large, parse_error, measure_error (an exception in our
measuring code), timeout, crash.
"""

import argparse
import errno
import fcntl
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import resource
import struct
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_RAW = Path("data/raw/gigamidi/v2.0.0")
DEFAULT_OUT = Path("data/manifest/gigamidi-v2.0.0")
HASH_STEPS_PER_BEAT = 48
MAX_ERROR_CHARS = 500
MAX_CONSECUTIVE_CRASHES = 50

SCHEMA = pa.schema([
    ("md5", pa.string()),
    ("file_index", pa.int32()),
    ("track_index", pa.int16()),
    ("split", pa.string()),
    ("shard", pa.string()),
    ("status", pa.string()),
    ("error", pa.string()),
    ("file_bytes", pa.int32()),
    ("tpq", pa.int32()),
    ("n_tracks", pa.int16()),
    ("program", pa.int16()),
    ("is_drum", pa.bool_()),
    ("name", pa.string()),
    ("note_count", pa.int32()),
    ("pitch_min", pa.int16()),
    ("pitch_max", pa.int16()),
    ("pitch_median", pa.float32()),
    ("poly_max", pa.int16()),
    ("poly_mean", pa.float32()),
    ("velocity_mean", pa.float32()),
    ("velocity_std", pa.float32()),
    ("duration_beats", pa.float32()),
    ("notes_per_bar", pa.float32()),
    ("grid_share", pa.float32()),
    ("track_hash", pa.string()),
    ("file_hash", pa.string()),
])


@dataclass(frozen=True)
class Settings:
    """Build settings, recorded in every done marker. All but `timeout_s` must match to resume,
    and so must the GigaMIDI revision and this module's code hash."""

    max_bytes: int = 16 * 1024 * 1024
    max_notes: int = 500_000
    timeout_s: float = 10.0
    limit: int | None = None
    parser: str = "src.data_prep.manifest:measure"


# ---------------------------------------------------------------- measuring one file


def _note_hash(onsets: np.ndarray, pitches: np.ndarray, durations: np.ndarray, tpq: int) -> str:
    """blake2b-64 of the sorted (onset, pitch, duration) triples in 1/48-beat steps, onset 0 = first note."""
    scale = HASH_STEPS_PER_BEAT / tpq
    on = np.rint(onsets * scale).astype(np.int64)
    on -= on.min()
    dur = np.rint(durations * scale).astype(np.int64)
    pitch = pitches.astype(np.int64)
    order = np.lexsort((dur, pitch, on))
    triples = np.stack([on[order], pitch[order], dur[order]], axis=1)
    return hashlib.blake2b(triples.tobytes(), digest_size=8).hexdigest()


def _polyphony(onsets: np.ndarray, durations: np.ndarray) -> tuple[int, float]:
    """Max and mean number of sounding notes, sampled at each distinct onset."""
    starts = np.sort(onsets)
    ends = np.sort(onsets + np.maximum(durations, 1))
    at = np.unique(starts)
    sounding = np.searchsorted(starts, at, side="right") - np.searchsorted(ends, at, side="right")
    return int(sounding.max()), float(sounding.mean())


def measure_track(track, tpq: int, beats_per_bar: float) -> dict:
    arr = track.notes.numpy()
    row = {
        "program": int(track.program),
        "is_drum": bool(track.is_drum),
        "name": track.name.replace("\x00", "").strip(),
        "note_count": int(len(arr["time"])),
    }
    if row["note_count"] == 0:
        return row
    onsets = arr["time"].astype(np.int64)
    durations = arr["duration"].astype(np.int64)
    pitches = arr["pitch"].astype(np.int16)
    velocities = arr["velocity"].astype(np.float32)
    poly_max, poly_mean = _polyphony(onsets, durations)
    span_beats = float((onsets + durations).max() - onsets.min()) / tpq
    on_grid = ((onsets * 4) % tpq == 0) | ((onsets * 6) % tpq == 0)
    row.update(
        pitch_min=int(pitches.min()),
        pitch_max=int(pitches.max()),
        pitch_median=float(np.median(pitches)),
        poly_max=poly_max,
        poly_mean=poly_mean,
        velocity_mean=float(velocities.mean()),
        velocity_std=float(velocities.std()),
        duration_beats=span_beats,
        notes_per_bar=row["note_count"] / max(span_beats / beats_per_bar, 1.0),
        grid_share=float(on_grid.mean()),
        track_hash=_note_hash(onsets, pitches, durations, tpq),
    )
    return row


def truncation(data: bytes) -> str | None:
    """Why the MIDI chunk layout says the file was cut short, or None.

    Walks every chunk by its length field and counts the track (MTrk) chunks. Truncated means: a
    track chunk running past the end, a file ending inside a track chunk header, or fewer track
    chunks than the header declares. Other chunk types are skipped, as the MIDI spec asks. A
    non-track chunk running past the end is junk after the music (HTML, padding) and ends the
    walk. symusic reads past the buffer on truncated files instead of failing.
    """
    if len(data) < 14 or data[:4] != b"MThd":
        return None
    declared = struct.unpack(">H", data[10:12])[0]
    pos, tracks = 8 + struct.unpack(">I", data[4:8])[0], 0
    while pos + 8 <= len(data):
        kind, length = data[pos:pos + 4], struct.unpack(">I", data[pos + 4:pos + 8])[0]
        if pos + 8 + length > len(data):
            if kind == b"MTrk":
                return f"track chunk {tracks} needs {length} bytes, {len(data) - pos - 8} left"
            break
        tracks += kind == b"MTrk"
        pos += 8 + length
    if 0 < len(data) - pos < 8 and b"MTrk".startswith(data[pos:pos + 4]):
        return f"file ends inside track chunk {tracks}'s header"
    if tracks < declared:
        return f"header declares {declared} tracks, found {tracks}"
    return None


def measure(data: bytes, max_bytes: int, max_notes: int) -> list[dict]:
    """Rows for one MIDI file: one per track, or a single `track_index = -1` row with the status."""
    import symusic

    base = {"file_bytes": len(data)}
    if len(data) > max_bytes:
        return [base | {"track_index": -1, "status": "too_large", "error": f"{len(data)} bytes"}]
    if cut := truncation(data):
        return [base | {"track_index": -1, "status": "parse_error", "error": f"truncated: {cut}"}]
    try:
        score = symusic.Score.from_midi(data)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"[:MAX_ERROR_CHARS]
        return [base | {"track_index": -1, "status": "parse_error", "error": msg}]

    total = sum(len(t.notes) for t in score.tracks)
    base |= {"tpq": int(score.tpq), "n_tracks": len(score.tracks)}
    if score.tpq <= 0:
        return [base | {"track_index": -1, "status": "parse_error", "error": f"tpq {score.tpq}"}]
    if total == 0:
        return [base | {"track_index": -1, "status": "empty"}]
    if total > max_notes:
        return [base | {"track_index": -1, "status": "too_large", "error": f"{total} notes"}]

    ts = score.time_signatures
    valid = len(ts) and ts[0].numerator > 0 and ts[0].denominator > 0
    beats_per_bar = ts[0].numerator * 4 / ts[0].denominator if valid else 4.0
    rows = [
        base | {"track_index": i, "status": "ok"} | measure_track(t, score.tpq, beats_per_bar)
        for i, t in enumerate(score.tracks)
    ]
    voiced = [t.notes.numpy() for t in score.tracks if len(t.notes)]
    drum_offset = [128 if t.is_drum else 0 for t in score.tracks if len(t.notes)]
    file_hash = _note_hash(
        np.concatenate([a["time"].astype(np.int64) for a in voiced]),
        np.concatenate([a["pitch"].astype(np.int64) + off for a, off in zip(voiced, drum_offset)]),
        np.concatenate([a["duration"].astype(np.int64) for a in voiced]),
        score.tpq,
    )
    for r in rows:
        r["file_hash"] = file_hash
    return rows


# ---------------------------------------------------------------- worker processes


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _resolve(path: str):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def _worker(conn, settings: Settings) -> None:
    parse = _resolve(settings.parser)
    while (batch := conn.recv()) is not None:
        for key, data in batch:
            try:
                rows = parse(data, settings.max_bytes, settings.max_notes)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"[:MAX_ERROR_CHARS]
                rows = [{"file_bytes": len(data), "track_index": -1, "status": "measure_error", "error": msg}]
            conn.send((key, rows, _peak_rss_bytes()))


class Worker:
    def __init__(self, ctx, settings: Settings):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, settings), daemon=True)
        self.proc.start()
        child.close()
        self.inflight: deque = deque()
        self.deadline = float("inf")

    def give(self, batch: list, timeout_s: float) -> None:
        self.inflight.extend(batch)
        self.conn.send([(key, data) for key, _, data in batch])
        self.deadline = time.monotonic() + timeout_s

    def kill(self) -> None:
        self.proc.kill()
        self.proc.join()
        self.conn.close()


class Pool:
    """Workers that each parse one batch at a time, with a per-file deadline."""

    def __init__(self, n: int, settings: Settings, batch_size: int):
        self.ctx = mp.get_context("spawn")
        self.settings = settings
        self.batch_size = batch_size
        self.workers = [Worker(self.ctx, settings) for _ in range(n)]
        self.peak_worker_rss = 0
        self.consecutive_crashes = 0

    def reset(self) -> None:
        """Kill every worker and start fresh ones, dropping any in-flight files."""
        for w in self.workers:
            w.kill()
        self.workers = [Worker(self.ctx, self.settings) for _ in self.workers]
        self.consecutive_crashes = 0

    def close(self) -> None:
        for w in self.workers:
            if w.proc.is_alive():
                try:
                    w.conn.send(None)
                except OSError:
                    pass
            w.proc.join(timeout=5)
            if w.proc.is_alive():
                w.kill()

    def _replace(self, w: Worker, status: str, requeue: deque) -> tuple:
        culprit = w.inflight.popleft()
        requeue.extendleft(reversed(w.inflight))
        w.kill()
        self.workers[self.workers.index(w)] = Worker(self.ctx, self.settings)
        self.consecutive_crashes += 1
        if self.consecutive_crashes > MAX_CONSECUTIVE_CRASHES:
            raise RuntimeError(f"{MAX_CONSECUTIVE_CRASHES} workers in a row died; last on {culprit[1]}")
        key, _, data = culprit
        detail = f"no result within {self.settings.timeout_s}s" if status == "timeout" else "worker died"
        return key, [{"file_bytes": len(data), "track_index": -1, "status": status, "error": detail}]

    def run(self, items):
        """Yield (key, rows) for every (key, md5, bytes) in `items`, in completion order."""
        source = iter(items)
        queue: deque = deque()
        exhausted = False
        while True:
            for w in self.workers:
                if w.inflight:
                    continue
                while len(queue) < self.batch_size and not exhausted:
                    nxt = next(source, None)
                    if nxt is None:
                        exhausted = True
                    else:
                        queue.append(nxt)
                if not queue:
                    break
                w.give([queue.popleft() for _ in range(min(self.batch_size, len(queue)))], self.settings.timeout_s)
            busy = [w for w in self.workers if w.inflight]
            if not busy:
                return
            wait_s = max(0.0, min(w.deadline for w in busy) - time.monotonic())
            ready = wait([w.conn for w in busy], timeout=wait_s)
            for w in busy:
                if w.conn in ready:
                    try:
                        key, rows, rss = w.conn.recv()
                    except (EOFError, OSError):
                        yield self._replace(w, "crash", queue)
                        continue
                    assert key == w.inflight[0][0]
                    w.inflight.popleft()
                    w.deadline = time.monotonic() + self.settings.timeout_s if w.inflight else float("inf")
                    self.peak_worker_rss = max(self.peak_worker_rss, rss)
                    self.consecutive_crashes = 0
                    yield key, rows
                elif w.inflight and time.monotonic() >= w.deadline:
                    yield self._replace(w, "timeout", queue)


# ---------------------------------------------------------------- shards and output


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def tmp_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def commit(path: Path) -> None:
    """fsync `path`'s tmp file, then rename it over `path`."""
    tmp = tmp_path(path)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def write_atomic(path: Path, write) -> None:
    """Call write(tmp_path), then commit it to `path`."""
    write(tmp_path(path))
    commit(path)


def shard_files(raw: Path, select: list[str] | None) -> list[Path]:
    shards = sorted(raw.glob("*/*.parquet"))
    if select:
        shards = [s for s in shards if any(pat in f"{s.parent.name}/{s.stem}" for pat in select)]
    return shards


def iter_shard(path: Path, limit: int | None):
    """(file_index, md5, bytes) for each file, streamed by record batch (the column is >2 GB)."""
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["md5", "music"], batch_size=1024):
        for md5, data in zip(batch.column("md5").to_pylist(), batch.column("music").to_pylist()):
            if limit is not None and index >= limit:
                return
            yield index, md5, data
            index += 1


ROWS_PER_WRITE = 50_000


def code_sha256() -> str:
    """sha256 of this module's source: the manifest's code version."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def source_revision(raw: Path) -> str | None:
    """The Hub revision from fetch.json next to the raw shards, if there is one."""
    for d in (raw, *raw.parents[:2]):
        if (d / "fetch.json").exists():
            return json.loads((d / "fetch.json").read_text())["revision"]
    return None


def build_shard(src: Path, dst: Path, pool: Pool, settings: Settings, log=print, provenance=None) -> dict:
    split, name = src.parent.name, src.stem
    md5s: dict[int, str] = {}

    def items():
        for index, md5, data in iter_shard(src, settings.limit):
            md5s[index] = md5
            yield index, md5, data

    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(tmp_path(dst), SCHEMA, compression="zstd")
    rows, n_rows, statuses, files = [], 0, Counter(), 0
    start = last_log = time.monotonic()
    try:
        for index, file_rows in pool.run(items()):
            files += 1
            statuses[file_rows[0]["status"]] += 1
            md5 = md5s.pop(index)
            for r in file_rows:
                r.update(md5=md5, file_index=index, split=split, shard=name)
            rows.extend(file_rows)
            if len(rows) >= ROWS_PER_WRITE:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                n_rows += len(rows)
                rows = []
            if time.monotonic() - last_log > 30:
                last_log = time.monotonic()
                log(f"  {split}/{name}: {files:,} files, {files / (last_log - start):,.0f} files/s")
        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        n_rows += len(rows)
        writer.close()
        commit(dst)
    except BaseException:
        writer.close()
        tmp_path(dst).unlink(missing_ok=True)
        raise

    elapsed = time.monotonic() - start
    marker = {
        "shard": f"{split}/{name}",
        "files": files,
        "rows": n_rows,
        "by_status": dict(statuses),
        "seconds": round(elapsed, 1),
        "settings": asdict(settings),
        **(provenance or {}),
    }
    write_atomic(dst.with_suffix(".done.json"), lambda tmp: tmp.write_text(json.dumps(marker, indent=2) + "\n"))
    return marker


def content_settings(settings: dict) -> dict:
    """The settings that change the manifest's content: all but timeout_s."""
    return {k: v for k, v in settings.items() if k != "timeout_s"}


class OutputLocked(RuntimeError):
    pass


def lock_output(out: Path):
    """Hold an exclusive lock on <out>/.lock for the life of the returned file object."""
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / ".lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise OutputLocked(f"another manifest build holds {out / '.lock'}")
    return fh


def build(raw: Path, out: Path, settings: Settings, workers: int, batch_size: int = 32,
          select: list[str] | None = None, log=print) -> dict:
    """Build every selected shard that has no done marker; return the run summary.

    A shard that raises is logged under summary["failed"] and skipped; the next run retries it.
    A full disk (ENOSPC) aborts the run instead.
    """
    lock = lock_output(out)
    try:
        todo = []
        provenance = {"revision": source_revision(raw), "code_sha256": code_sha256()}
        for src in shard_files(raw, select):
            dst = out / src.parent.name / f"{src.stem}.parquet"
            done = dst.with_suffix(".done.json")
            if done.exists():
                marker = json.loads(done.read_text())
                recorded = marker["settings"]
                if content_settings(recorded) != content_settings(asdict(settings)):
                    raise ValueError(f"{done} was built with {recorded}; use a new --out for {asdict(settings)}")
                for key, now in provenance.items():
                    if marker.get(key) != now:
                        raise ValueError(f"{done} was built with {key} {marker.get(key)}, this run has {now}; "
                                         "use a new --out")
                continue
            todo.append((src, dst))
        log(f"{len(todo)} shard(s) to build into {out}")

        started = time.time()
        summary = {"started": started, "shards": [], "failed": {}, "by_status": Counter(), "files": 0, "rows": 0}
        pool = Pool(workers, settings, batch_size)
        try:
            for src, dst in todo:
                shard = f"{src.parent.name}/{src.stem}"
                try:
                    marker = build_shard(src, dst, pool, settings, log, provenance)
                except Exception as e:
                    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
                        raise
                    summary["failed"][shard] = f"{type(e).__name__}: {e}"[:MAX_ERROR_CHARS]
                    log(f"  {shard}: FAILED, skipped: {summary['failed'][shard]}")
                    pool.reset()
                    continue
                log(f"  {marker['shard']}: {marker['files']:,} files in {marker['seconds']}s {marker['by_status']}")
                summary["shards"].append(marker["shard"])
                summary["files"] += marker["files"]
                summary["rows"] += marker["rows"]
                summary["by_status"].update(marker["by_status"])
                summary |= {
                    "seconds": round(time.time() - started, 1),
                    "files_per_s": round(summary["files"] / max(time.time() - started, 1e-9), 1),
                    "peak_rss_parent_mb": _peak_rss_bytes() // 2**20,
                    "peak_rss_worker_mb": pool.peak_worker_rss // 2**20,
                    "workers": workers,
                    "settings": asdict(settings),
                }
                write_atomic(out / "summary.json",
                             lambda tmp: tmp.write_text(json.dumps(summary, indent=2, default=dict) + "\n"))
        finally:
            pool.close()
        summary["by_status"] = dict(summary["by_status"])
        return summary
    finally:
        lock.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = Settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--shards", nargs="+", help="substrings of '<split>/<name>' to build, e.g. validation/00000")
    p.add_argument("--limit", type=int, default=d.limit, help="first N files per shard (for POCs)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--batch-size", type=int, default=32, help="files sent to a worker at a time")
    p.add_argument("--timeout", type=float, default=d.timeout_s, help="seconds per file before the worker is killed")
    p.add_argument("--max-bytes", type=int, default=d.max_bytes)
    p.add_argument("--max-notes", type=int, default=d.max_notes)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = Settings(max_bytes=args.max_bytes, max_notes=args.max_notes, timeout_s=args.timeout, limit=args.limit)
    try:
        summary = build(args.raw, args.out, settings, args.workers, args.batch_size, args.shards)
    except (OutputLocked, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        print(f"disk full writing to {args.out}: {e}\nfree some space and rerun; finished shards are kept",
              file=sys.stderr)
        return 3
    print(json.dumps({k: summary[k] for k in ("files", "rows", "by_status", "failed")}, default=dict))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
