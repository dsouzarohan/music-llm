import hashlib
import json

from src.data_prep.fetch import DEFAULT_INCLUDE, RemoteFile, select, verify, write_record


def _remote(path, data):
    return RemoteFile(path, len(data), hashlib.sha256(data).hexdigest())


def test_default_include_selects_v2_shards_and_metadata_only():
    files = [RemoteFile(p, 1, None) for p in [
        "v2.0.0/train/00000.parquet",
        "v2.0.0/validation/00001.parquet",
        "v1.0.0/train.parquet",
        "no-drums/train.parquet",
        "Final_GigaMIDI_V2.0_Final.zip",
        "Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv",
        "README.md",
    ]]
    picked = {f.path for f in select(files, DEFAULT_INCLUDE)}
    assert picked == {
        "v2.0.0/train/00000.parquet",
        "v2.0.0/validation/00001.parquet",
        "Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv",
        "README.md",
    }


def test_verify_reports_missing_short_and_corrupt_files(tmp_path):
    good, short, corrupt = b"abcdef", b"0123456789", b"xyz"
    (tmp_path / "a").mkdir()
    (tmp_path / "a/good.parquet").write_bytes(good)
    (tmp_path / "short.parquet").write_bytes(short[:4])
    (tmp_path / "corrupt.parquet").write_bytes(b"xyQ")
    expected = [
        _remote("a/good.parquet", good),
        _remote("short.parquet", short),
        _remote("corrupt.parquet", corrupt),
        _remote("missing.parquet", b"1"),
    ]

    sizes_only = verify(tmp_path, expected)
    assert sizes_only == ["size: short.parquet is 4 bytes, Hub says 10", "missing: missing.parquet"]

    with_hash = verify(tmp_path, expected, check_sha256=True)
    assert "sha256: corrupt.parquet does not match the Hub" in with_hash
    assert not any("good.parquet" in p for p in with_hash)


def test_write_record_is_complete_json(tmp_path):
    files = [_remote("x.parquet", b"12")]
    write_record(tmp_path, "abc123", files, sha256=False)
    record = json.loads((tmp_path / "fetch.json").read_text())
    assert record["revision"] == "abc123"
    assert record["total_bytes"] == 2
    assert not (tmp_path / "fetch.json.tmp").exists()


def test_partial_fetch_adds_to_the_record_instead_of_replacing_it(tmp_path):
    write_record(tmp_path, "abc123", [_remote("a.parquet", b"12"), _remote("b.parquet", b"345")], sha256=False)
    write_record(tmp_path, "abc123", [_remote("b.parquet", b"345")], sha256=True)
    record = json.loads((tmp_path / "fetch.json").read_text())
    assert [(f["path"], f["sha256_checked"]) for f in record["files"]] == [("a.parquet", False), ("b.parquet", True)]
    assert record["total_bytes"] == 5

    write_record(tmp_path, "def456", [_remote("c.parquet", b"1")], sha256=False)
    record = json.loads((tmp_path / "fetch.json").read_text())
    assert record["revision"] == "def456" and [f["path"] for f in record["files"]] == ["c.parquet"]
