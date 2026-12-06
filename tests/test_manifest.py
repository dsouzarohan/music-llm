import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import symusic

from src.data_prep import manifest
from src.data_prep.manifest import OutputLocked, Settings, build, lock_output, measure

EVIL = Settings(timeout_s=1.0, parser="tests.test_manifest:evil_parse")


def evil_parse(data, max_bytes, max_notes):
    """measure(), except b"HANG" sleeps past any timeout and b"CRASH" kills the worker."""
    if data == b"HANG":
        time.sleep(60)
    if data == b"CRASH":
        os._exit(1)
    if data == b"RAISE":
        raise ValueError("bug in measuring code")
    return measure(data, max_bytes, max_notes)


def midi(tracks, tpq=480, time_signature=None) -> bytes:
    """tracks: list of (name, program, is_drum, [(time, duration, pitch, velocity), ...])."""
    score = symusic.Score(tpq)
    if time_signature:
        score.time_signatures.append(symusic.TimeSignature(0, *time_signature))
    for name, program, is_drum, notes in tracks:
        t = symusic.Track(name=name, program=program, is_drum=is_drum)
        for n in notes:
            t.notes.append(symusic.Note(*n))
        score.tracks.append(t)
    return score.dumps_midi()


RIFF = [(0, 240, 40, 100), (0, 240, 47, 100), (240, 240, 40, 90), (480, 240, 43, 80), (727, 240, 45, 70)]
BASS = [(0, 960, 28, 100)]
GOOD = midi([("Dist Gtr\x00", 30, False, RIFF), ("bass", 33, False, BASS)])


def shard(path: Path, files: list[bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "music": pa.array(files, pa.binary()),
        "md5": [f"md5-{i}" for i in range(len(files))],
        "num_tracks": [0] * len(files),
    }), path)
    return path


def rows(out: Path, name: str) -> list[dict]:
    return sorted(pq.read_table(out / name).to_pylist(), key=lambda r: (r["file_index"], r["track_index"]))


# ---------------------------------------------------------------- measure()


def test_measure_good_file():
    guitar, bass = measure(GOOD, 10**6, 10**6)
    assert guitar["status"] == bass["status"] == "ok"
    assert (guitar["track_index"], guitar["program"], guitar["is_drum"], guitar["name"]) == (0, 30, False, "Dist Gtr")
    assert (guitar["note_count"], guitar["pitch_min"], guitar["pitch_max"], guitar["pitch_median"]) == (5, 40, 47, 43)
    assert guitar["poly_max"] == 2
    assert guitar["poly_mean"] == pytest.approx((2 + 1 + 1 + 1) / 4)
    assert guitar["grid_share"] == pytest.approx(4 / 5)
    assert guitar["duration_beats"] == pytest.approx((727 + 240) / 480)
    assert guitar["notes_per_bar"] == 5.0
    assert guitar["tpq"] == 480 and guitar["n_tracks"] == 2
    assert guitar["track_hash"] != bass["track_hash"]
    assert guitar["file_hash"] == bass["file_hash"]


def test_hashes_ignore_tpq_and_leading_silence():
    doubled = [(2 * t + 1920, 2 * d, p, v) for t, d, p, v in RIFF]
    a = measure(midi([("g", 30, False, RIFF)], tpq=480), 10**6, 10**6)[0]
    b = measure(midi([("g", 30, False, doubled)], tpq=960), 10**6, 10**6)[0]
    assert a["track_hash"] == b["track_hash"]
    assert a["file_hash"] == b["file_hash"]
    transposed = [(t, d, p + 2, v) for t, d, p, v in RIFF]
    c = measure(midi([("g", 30, False, transposed)]), 10**6, 10**6)[0]
    assert c["track_hash"] != a["track_hash"]


def test_zero_numerator_time_signature_falls_back_to_4_4():
    notes = [(i * 480, 480, 60, 100) for i in range(8)]
    [row] = measure(midi([("p", 0, False, notes)], time_signature=(0, 4)), 10**6, 10**6)
    assert row["status"] == "ok"
    assert row["notes_per_bar"] == pytest.approx(4.0)


def test_notes_per_bar_uses_time_signature():
    notes = [(i * 480, 480, 60, 100) for i in range(6)]
    row = measure(midi([("p", 0, False, notes)], time_signature=(3, 4)), 10**6, 10**6)[0]
    assert row["notes_per_bar"] == pytest.approx(3.0)


def test_empty_files():
    no_notes = measure(midi([("silent", 0, False, [])]), 10**6, 10**6)
    no_tracks = measure(midi([]), 10**6, 10**6)
    for r in (no_notes, no_tracks):
        assert [x["status"] for x in r] == ["empty"]
        assert r[0]["track_index"] == -1


def test_symusic_drops_empty_tracks():
    r = measure(midi([("silent", 0, False, []), ("g", 30, False, RIFF)]), 10**6, 10**6)
    assert [(x["track_index"], x["name"], x["note_count"]) for x in r] == [(0, "g", 5)]


@pytest.mark.parametrize("data", [b"not a midi file at all", b""])
def test_corrupt_files_are_parse_errors(data):
    [row] = measure(data, 10**6, 10**6)
    assert row["status"] == "parse_error"
    assert row["error"].startswith("RuntimeError")


@pytest.mark.parametrize("cut", [20, 30, len(GOOD) // 2, len(GOOD) - 1])
def test_truncated_files_are_parse_errors_every_time(cut):
    for _ in range(200):
        [row] = measure(GOOD[:cut], 10**6, 10**6)
        assert row["status"] == "parse_error"
        assert row["error"].startswith("truncated")


def test_junk_after_the_last_track_is_ignored():
    assert [r["status"] for r in measure(GOOD + b"<!-- html -->", 10**6, 10**6)] == ["ok", "ok"]
    assert [r["status"] for r in measure(GOOD + b"\x1a" * 7, 10**6, 10**6)] == ["ok", "ok"]


def test_oversized_files():
    [by_bytes] = measure(GOOD, max_bytes=len(GOOD) - 1, max_notes=10**6)
    [by_notes] = measure(GOOD, max_bytes=10**6, max_notes=5)
    assert by_bytes["status"] == by_notes["status"] == "too_large"
    assert by_notes["error"] == "6 notes"


# ---------------------------------------------------------------- build()


def test_build_writes_rows_markers_and_summary(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD, b"junk", midi([])])
    shard(raw / "validation/00000.parquet", [GOOD])
    summary = build(raw, out, Settings(), workers=2, log=lambda *_: None)

    train = rows(out, "train/00000.parquet")
    assert [(r["file_index"], r["track_index"], r["status"]) for r in train] == [
        (0, 0, "ok"), (0, 1, "ok"), (1, -1, "parse_error"), (2, -1, "empty"),
    ]
    assert train[0]["md5"] == "md5-0" and train[0]["split"] == "train" and train[0]["shard"] == "00000"
    marker = json.loads((out / "train/00000.done.json").read_text())
    assert marker["files"] == 3 and marker["rows"] == 4
    assert marker["by_status"] == {"ok": 1, "parse_error": 1, "empty": 1}
    assert marker["code_sha256"] == manifest.code_sha256() and marker["revision"] is None
    assert summary["files"] == 4 and summary["by_status"]["ok"] == 2
    assert json.loads((out / "summary.json").read_text())["files"] == 4
    assert not list(out.rglob("*.tmp"))


def test_hang_and_crash_kill_one_worker_not_the_run(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    files = [GOOD, b"HANG", GOOD, b"CRASH", GOOD, b"RAISE", GOOD]
    shard(raw / "train/00000.parquet", files)
    build(raw, out, EVIL, workers=2, batch_size=3, log=lambda *_: None)

    by_file = {}
    for r in rows(out, "train/00000.parquet"):
        by_file.setdefault(r["file_index"], set()).add(r["status"])
    assert by_file == {0: {"ok"}, 1: {"timeout"}, 2: {"ok"}, 3: {"crash"}, 4: {"ok"}, 5: {"measure_error"}, 6: {"ok"}}


def test_rerun_skips_done_shards_and_redoes_unfinished_ones(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD])
    shard(raw / "train/00001.parquet", [GOOD, GOOD])
    build(raw, out, Settings(), workers=1, select=["train/00000"], log=lambda *_: None)
    done_mtime = (out / "train/00000.parquet").stat().st_mtime_ns

    (out / "train/00001.parquet.tmp").write_bytes(b"half-written")
    (out / "train/00001.parquet").write_bytes(b"left by a crash before the marker")
    summary = build(raw, out, Settings(), workers=1, log=lambda *_: None)

    assert summary["shards"] == ["train/00001"]
    assert (out / "train/00000.parquet").stat().st_mtime_ns == done_mtime
    assert len(rows(out, "train/00001.parquet")) == 4
    assert not list(out.rglob("*.tmp"))


def test_failed_shard_is_skipped_and_retried_next_run(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD] * 40)
    shard(raw / "train/00001.parquet", [GOOD] * 3)
    real = manifest.iter_shard

    def broken(path, limit):
        if path.stem == "00000":
            yield from list(real(path, limit))[:20]
            raise OSError("corrupt row group")
        yield from real(path, limit)

    monkeypatch.setattr(manifest, "iter_shard", broken)
    summary = build(raw, out, Settings(), workers=2, batch_size=4, log=lambda *_: None)
    assert summary["failed"] == {"train/00000": "OSError: corrupt row group"}
    assert summary["shards"] == ["train/00001"]
    assert len(rows(out, "train/00001.parquet")) == 6
    assert {r["md5"] for r in rows(out, "train/00001.parquet")} == {"md5-0", "md5-1", "md5-2"}
    assert not (out / "train/00000.parquet").exists()
    assert not list(out.rglob("*.tmp"))

    monkeypatch.setattr(manifest, "iter_shard", real)
    assert build(raw, out, Settings(), workers=1, log=lambda *_: None)["shards"] == ["train/00000"]


def test_full_disk_aborts_and_removes_the_tmp_file(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD] * 3)
    shard(raw / "train/00001.parquet", [GOOD] * 3)

    def no_space(path):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(manifest, "commit", no_space)
    with pytest.raises(OSError, match="No space"):
        build(raw, out, Settings(), workers=1, log=lambda *_: None)
    assert not list(out.rglob("*.parquet*"))


def test_corrupt_input_shard_is_reported_not_fatal(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    good = shard(raw / "train/00000.parquet", [GOOD] * 3)
    (raw / "train/00001.parquet").write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    summary = build(raw, out, Settings(), workers=1, log=lambda *_: None)
    assert summary["shards"] == ["train/00000"]
    assert list(summary["failed"]) == ["train/00001"]


def test_kill_9_mid_run_then_resume(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD, GOOD])
    shard(raw / "train/00001.parquet", [GOOD, b"HANG", GOOD])
    code = (
        "from pathlib import Path; from src.data_prep.manifest import build, Settings; "
        f"build(Path({str(raw)!r}), Path({str(out)!r}), "
        "Settings(timeout_s=60, parser='tests.test_manifest:evil_parse'), workers=1)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parents[1], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while not (out / "train/00000.done.json").exists():
            assert time.monotonic() < deadline, "first shard never finished"
            time.sleep(0.1)
        time.sleep(0.5)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()

    assert not (out / "train/00001.parquet").exists()
    assert not (out / "train/00001.done.json").exists()
    summary = build(raw, out, Settings(timeout_s=1, parser="tests.test_manifest:evil_parse"), workers=1,
                    log=lambda *_: None)
    assert summary["shards"] == ["train/00001"]
    statuses = [r["status"] for r in rows(out, "train/00001.parquet") if r["track_index"] <= 0]
    assert statuses == ["ok", "timeout", "ok"]


def test_settings_change_needs_a_new_output_dir(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD])
    build(raw, out, Settings(), workers=1, log=lambda *_: None)
    with pytest.raises(ValueError, match="new --out"):
        build(raw, out, Settings(max_notes=10), workers=1, log=lambda *_: None)


def test_second_build_on_the_same_output_is_refused(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD])
    held = lock_output(out)
    try:
        with pytest.raises(OutputLocked):
            build(raw, out, Settings(), workers=1, log=lambda *_: None)
    finally:
        held.close()
    build(raw, out, Settings(), workers=1, log=lambda *_: None)


def _with_alien_chunk(data: bytes) -> bytes:
    """Insert a Yamaha-XF-style 'XFIH' chunk between the first and second track chunks."""
    first_len = int.from_bytes(data[18:22], "big")
    cut = 22 + first_len
    return data[:cut] + b"XFIH" + (4).to_bytes(4, "big") + b"meta" + data[cut:]


def test_unknown_chunks_between_tracks_are_skipped_not_truncation():
    data = _with_alien_chunk(GOOD)
    assert manifest.truncation(data) is None
    assert manifest.truncation(data[:-3]) is not None


def test_one_failed_shard_does_not_poison_the_next(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [b"CRASH"] * 3)
    shard(raw / "train/00001.parquet", [GOOD, b"CRASH", GOOD])
    monkeypatch.setattr(manifest, "MAX_CONSECUTIVE_CRASHES", 2)
    summary = build(raw, out, EVIL, workers=1, batch_size=1, log=lambda *_: None)
    assert list(summary["failed"]) == ["train/00000"]
    assert summary["shards"] == ["train/00001"]
    assert summary["by_status"] == {"ok": 2, "crash": 1}


def test_resume_refuses_a_different_code_version(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    shard(raw / "train/00000.parquet", [GOOD])
    shard(raw / "train/00001.parquet", [GOOD])
    build(raw, out, Settings(), workers=1, select=["train/00000"], log=lambda *_: None)
    monkeypatch.setattr(manifest, "code_sha256", lambda: "edited")
    with pytest.raises(ValueError, match="code_sha256"):
        build(raw, out, Settings(), workers=1, log=lambda *_: None)
