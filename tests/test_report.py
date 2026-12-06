import json
import shutil

import miditok
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_prep import report
from src.data_prep.manifest import Settings, build
from tests.test_manifest import BASS, GOOD, RIFF, midi

DRUMS = [(0, 120, 36, 100), (480, 120, 38, 100)]


def test_report_on_a_tiny_manifest(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "manifest"
    shift = lambda notes: [(t + 960, d, p, v) for t, d, p, v in notes]  # noqa: E731
    files = [
        GOOD,                                                            # guitar + bass
        midi([("gtr copy", 30, False, shift(RIFF)), ("bass", 33, False, shift(BASS))]),  # same notes, later
        midi([("drums", 0, True, DRUMS)]),
        b"junk",
    ]
    (raw / "train").mkdir(parents=True)
    pq.write_table(pa.table({
        "music": pa.array(files, pa.binary()),
        "md5": [f"md5-{i}" for i in range(4)],
        "Type": ["no-drums", "no-drums", "drums-only", "no-drums"],
        "NOMML": [[0, 12], [0, 12], [0], None],
    }), raw / "train/00000.parquet")
    build(raw, out, Settings(), workers=1, log=lambda *_: None)
    tok_path = tmp_path / "tokenizer.json"
    miditok.REMI(miditok.TokenizerConfig(use_programs=True)).save(tok_path)

    r = report.build_report(out, raw, tok_path, sample=10)

    assert r["statuses"]["by_status"] == {"ok": 3, "parse_error": 1}
    assert r["duplicates"]["files_by_note_hash"] == {"items": 3, "unique": 2, "redundant": 1, "groups_with_copies": 1}
    assert r["duplicates"]["guitar_tracks_by_note_hash"]["redundant"] == 1
    est = r["estimates"]["guitar"]
    assert (est["tracks"], est["unique_tracks"], est["notes"], est["unique_notes"]) == (2, 1, 10, 5)
    assert r["tokens"]["groups"]["guitar"]["tokens_per_note"] > 1
    assert {d["Type"]: d["files"] for d in r["drum_types"]} == {"no-drums": 2, "drums-only": 1}
    played = [x for x in r["expressiveness"]["all"] if x["nomml_band"] == "played (12)"]
    assert sum(x["tracks"] for x in played) == 2
    assert len(r["version"]["id"]) == 12
    md = report.render(r)
    assert "## Chinchilla check" in md and "| guitar |" in md
    json.dumps(r, default=str)


def _tiny(tmp_path, files, nomml):
    raw, out = tmp_path / "raw", tmp_path / "manifest"
    (raw / "train").mkdir(parents=True)
    pq.write_table(pa.table({
        "music": pa.array(files, pa.binary()),
        "md5": [f"md5-{i}" for i in range(len(files))],
        "NOMML": nomml,
    }), raw / "train/00000.parquet")
    tok_path = tmp_path / "tokenizer.json"
    miditok.REMI(miditok.TokenizerConfig(use_programs=True)).save(tok_path)
    return raw, out, tok_path


def test_no_guitar_tracks_and_nomml_length_mismatch(tmp_path):
    raw, out, tok = _tiny(tmp_path, [midi([("p", 0, False, BASS), ("b", 33, False, BASS)])], [[12]])
    build(raw, out, Settings(), workers=1, log=lambda *_: None)
    r = report.build_report(out, raw, tok, sample=5)
    assert r["estimates"]["guitar"]["tracks"] == 0
    assert {x["nomml_band"] for x in r["expressiveness"]["all"]} == {"unknown"}


def test_version_ignores_timeout_and_unfinished_shards(tmp_path):
    raw, out, tok = _tiny(tmp_path, [GOOD], [[0, 0]])
    build(raw, out, Settings(timeout_s=10), workers=1, log=lambda *_: None)
    shutil.copy(out / "train/00000.parquet", out / "train/00001.parquet")
    marker = json.loads((out / "train/00000.done.json").read_text())
    marker["settings"]["timeout_s"] = 30
    (out / "train/00002.done.json").write_text(json.dumps(marker))
    shutil.copy(out / "train/00000.parquet", out / "train/00002.parquet")

    v = report.manifest_version(out)
    assert v["timeouts"] == [10, 30] and v["shards"] == 2
    assert report.load_manifest(out).height == 2 * 2
