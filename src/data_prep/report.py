"""Data report over the GigaMIDI manifest: Markdown + JSON.

    uv run python -m src.data_prep.report --out docs/data/report-v0

Reads the manifest (`data/manifest/gigamidi-v2.0.0`), GigaMIDI's metadata columns from the raw
shards, and tokenizes a sample of tracks with the REMI+BPE tokenizer to estimate tokens per note.
Writes `<out>.md` and `<out>.json`.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from src.data_prep.manifest import DEFAULT_OUT as DEFAULT_MANIFEST, DEFAULT_RAW, content_settings

DEFAULT_TOKENIZER = Path("data/studio-corpus/tokenized/config/tokenizer.json")
FAMILIES = ["Piano", "Chromatic Percussion", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
            "Reed", "Pipe", "Synth Lead", "Synth Pad", "Synth Effects", "Ethnic", "Percussive", "Sound Effects"]
GUITAR_PROGRAMS = range(24, 32)
META_COLS = ["md5", "Type", "NOMML", "artist", "title", "audio_text_matches_mbid", "music_style_scraped"]
TOKENS_PER_PARAM = 20
MAX_EPOCHS = 4
TARGET_PARAMS = 30_000_000


# ---------------------------------------------------------------- loading


def load_manifest(manifest: Path) -> pl.DataFrame:
    """Every finished shard: those with a done marker."""
    done = [p for p in sorted(manifest.glob("*/*.parquet")) if p.with_suffix(".done.json").exists()]
    return pl.read_parquet(done)


def load_meta(raw: Path) -> pl.DataFrame:
    """GigaMIDI's per-file metadata, with null columns for any the shards don't have."""
    frames = []
    for path in sorted(raw.glob("*/*.parquet")):
        have = set(pq.ParquetFile(path).schema_arrow.names)
        df = pl.read_parquet(path, columns=[c for c in META_COLS if c in have])
        missing = [c for c in META_COLS if c not in have]
        frames.append(df.with_columns([pl.lit(None).alias(c) for c in missing]).select(META_COLS))
    return pl.concat(frames, how="vertical_relaxed").unique("md5", keep="first")


def manifest_version(manifest: Path) -> dict:
    """Revision, code hash and content settings from the done markers, and an id hashing all three.

    `timeout_s` may differ between shards (a resumed build may change it), so it's left out of the
    id and listed under `timeouts`.
    """
    markers = [json.loads(p.read_text()) for p in sorted(manifest.glob("*/*.done.json"))]
    keys = {json.dumps([m.get("revision"), m.get("code_sha256"), content_settings(m["settings"])], sort_keys=True)
            for m in markers}
    if len(keys) != 1:
        raise ValueError(f"{manifest} mixes {len(keys)} revisions / code versions / settings")
    revision, code, settings = json.loads(keys.pop())
    version_id = hashlib.blake2b(json.dumps([revision, code, settings], sort_keys=True).encode(), digest_size=6)
    return {"id": version_id.hexdigest(), "revision": revision, "code_sha256": code, "settings": settings,
            "timeouts": sorted({m["settings"]["timeout_s"] for m in markers}), "shards": len(markers)}


# ---------------------------------------------------------------- sections


def statuses(m: pl.DataFrame) -> dict:
    files = m.unique(["split", "shard", "file_index"])
    by_status = dict(files["status"].value_counts().sort("count", descending=True).iter_rows())
    errors = (
        m.filter(pl.col("status") != "ok")
        .with_columns(kind=pl.col("error").fill_null("").str.replace_all(r"\d+", "N").str.slice(0, 90))
        .group_by("status", "kind").len().sort("len", descending=True).head(12)
    )
    return {"files": files.height, "rows": m.height, "by_status": by_status,
            "errors": [dict(zip(("status", "kind", "files"), r)) for r in errors.iter_rows()]}


def instruments(t: pl.DataFrame) -> dict:
    """Track counts by GM family (drums apart) and by guitar program. `t`: ok tracks with notes."""
    fam = t.with_columns(family=pl.when(pl.col("is_drum")).then(pl.lit("Drums"))
                         .otherwise(pl.col("program").map_elements(lambda p: FAMILIES[p // 8], return_dtype=pl.String)))
    families = fam.group_by("family").agg(tracks=pl.len(), notes=pl.col("note_count").sum()).sort("tracks", descending=True)
    guitar = (t.filter(~pl.col("is_drum") & pl.col("program").is_in(list(GUITAR_PROGRAMS)))
              .group_by("program").agg(tracks=pl.len(), notes=pl.col("note_count").sum()).sort("program"))
    return {"families": families.to_dicts(), "guitar_programs": guitar.to_dicts()}


def drum_types(meta: pl.DataFrame, ok_files: pl.DataFrame) -> list[dict]:
    joined = ok_files.join(meta.select("md5", "Type"), on="md5", how="left")
    return joined.group_by("Type").len().sort("len", descending=True).rename({"len": "files"}).to_dicts()


def expressiveness(t: pl.DataFrame, meta: pl.DataFrame) -> dict:
    """Played vs quantised per track: GigaMIDI's NOMML (12 = played) and our grid_share bands.

    NOMML is used only where its list has one entry per symusic track; otherwise "unknown".
    """
    j = (t.join(meta.select("md5", "NOMML"), on="md5", how="left")
         .with_columns(nomml=pl.when(pl.col("NOMML").list.len() == pl.col("n_tracks"))
                       .then(pl.col("NOMML").list.get(pl.col("track_index"), null_on_oob=True)))
         .with_columns(
             nomml_band=pl.when(pl.col("nomml") == 12).then(pl.lit("played (12)"))
             .when(pl.col("nomml").is_null()).then(pl.lit("unknown"))
             .otherwise(pl.lit("quantised (0-11)")),
             grid_band=pl.when(pl.col("grid_share") >= 0.9).then(pl.lit("on grid (>= 0.9)"))
             .when(pl.col("grid_share") >= 0.1).then(pl.lit("mixed (0.1-0.9)"))
             .otherwise(pl.lit("off grid (< 0.1)")),
             sequenced=pl.col("velocity_std") == 0,
             guitar=~pl.col("is_drum") & pl.col("program").is_in(list(GUITAR_PROGRAMS)),
         ))

    def table(df):
        return (df.group_by("nomml_band", "grid_band").agg(tracks=pl.len(), velocity_std_0=pl.col("sequenced").sum())
                .sort("tracks", descending=True).to_dicts())

    return {"all": table(j), "guitar": table(j.filter(pl.col("guitar")))}


def duplicates(ok_files: pl.DataFrame, t: pl.DataFrame) -> dict:
    def dup(df, col):
        n, unique = df.height, df[col].n_unique()
        groups = df.group_by(col).len().filter(pl.col("len") > 1).height
        return {"items": n, "unique": unique, "redundant": n - unique, "groups_with_copies": groups}

    pitched = t.filter(~pl.col("is_drum"))
    guitar = pitched.filter(pl.col("program").is_in(list(GUITAR_PROGRAMS)))
    return {
        "files_by_md5": dup(ok_files, "md5"),
        "files_by_note_hash": dup(ok_files, "file_hash"),
        "pitched_tracks_by_note_hash": dup(pitched, "track_hash"),
        "guitar_tracks_by_note_hash": dup(guitar, "track_hash"),
    }


def metadata_coverage(meta: pl.DataFrame) -> dict:
    def filled(col):
        s = meta[col]
        if s.dtype == pl.List:
            return s.list.len().fill_null(0) > 0
        return s.is_not_null() & (s.cast(pl.String).str.strip_chars() != "")

    styles = (meta.filter(filled("music_style_scraped")).group_by("music_style_scraped").len()
              .sort("len", descending=True).head(15).rename({"music_style_scraped": "style", "len": "files"}))
    return {
        "files": meta.height,
        "artist_and_title": int((filled("artist") & filled("title")).sum()),
        "mbid": int(filled("audio_text_matches_mbid").sum()),
        "style": int(filled("music_style_scraped").sum()),
        "top_styles": styles.to_dicts(),
    }


# ---------------------------------------------------------------- tokens


def sample_tracks(t: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """Up to n guitar tracks and n other pitched tracks, chosen at random."""
    guitar = pl.col("program").is_in(list(GUITAR_PROGRAMS))
    pitched = t.filter(~pl.col("is_drum"))
    parts = []
    for name, df in (("guitar", pitched.filter(guitar)), ("other_pitched", pitched.filter(~guitar))):
        parts.append(df.sample(min(n, df.height), seed=seed).with_columns(group=pl.lit(name)))
    return pl.concat(parts)


def tokens_per_note(sample: pl.DataFrame, raw: Path, tokenizer_path: Path) -> dict:
    """Encode each sampled track alone with the tokenizer; return tokens / notes per group."""
    import miditok
    import symusic

    tokenizer = miditok.REMI(params=tokenizer_path)
    wanted: dict[tuple, list] = {}
    for r in sample.iter_rows(named=True):
        wanted.setdefault((r["split"], r["shard"], r["file_index"]), []).append(r)

    counts = {}
    for split, shard in sorted({k[:2] for k in wanted}):
        index = 0
        for batch in pq.ParquetFile(raw / split / f"{shard}.parquet").iter_batches(columns=["music"], batch_size=2048):
            for data in batch.column("music").to_pylist():
                for r in wanted.get((split, shard, index), []):
                    score = symusic.Score.from_midi(data)
                    one = symusic.Score(score.tpq)
                    one.tempos, one.time_signatures = score.tempos, score.time_signatures
                    one.tracks.append(score.tracks[r["track_index"]])
                    seq = tokenizer.encode(one)
                    seq = seq[0] if isinstance(seq, list) else seq
                    c = counts.setdefault(r["group"], {"tracks": 0, "notes": 0, "tokens": 0})
                    c["tracks"] += 1
                    c["notes"] += r["note_count"]
                    c["tokens"] += len(seq.ids)
                index += 1
    for c in counts.values():
        c["tokens_per_note"] = c["tokens"] / max(c["notes"], 1)
    return {"tokenizer": str(tokenizer_path), "vocab": len(tokenizer), "groups": counts}


def token_estimates(t: pl.DataFrame, tpn: dict) -> dict:
    """notes × tokens-per-note for guitar and all pitched tracks, before and after exact dedup."""
    pitched = t.filter(~pl.col("is_drum"))
    guitar = pitched.filter(pl.col("program").is_in(list(GUITAR_PROGRAMS)))
    empty = {"tracks": 0, "notes": 0, "tokens": 0, "tokens_per_note": 0.0}
    g, o = tpn["groups"].get("guitar", empty), tpn["groups"].get("other_pitched", empty)
    rate_g = g["tokens_per_note"]
    rate_all = (g["tokens"] + o["tokens"]) / max(g["notes"] + o["notes"], 1)

    def est(df, rate):
        notes = int(df["note_count"].sum())
        unique_notes = int(df.unique("track_hash")["note_count"].sum())
        return {"tracks": df.height, "notes": notes, "tokens": int(notes * rate),
                "unique_tracks": df["track_hash"].n_unique(), "unique_notes": unique_notes,
                "unique_tokens": int(unique_notes * rate), "tokens_per_note": rate}

    out = {"guitar": est(guitar, rate_g), "all_pitched": est(pitched, rate_all)}
    target_unique = TARGET_PARAMS * TOKENS_PER_PARAM // MAX_EPOCHS
    for v in out.values():
        v["supports_params"] = v["unique_tokens"] * MAX_EPOCHS // TOKENS_PER_PARAM
        v["vs_30m_target"] = v["unique_tokens"] / target_unique
    out["target_unique_tokens_30m"] = target_unique
    return out


# ---------------------------------------------------------------- rendering


def _table(rows: list[dict], cols: list[str], fmt=None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(fmt[c](v) if c in fmt else f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _m(n: int) -> str:
    return f"{n / 1e6:,.1f}M"


def render(r: dict) -> str:
    s, v, tok, d, meta = r["statuses"], r["version"], r["tokens"], r["duplicates"], r["metadata"]
    est = r["estimates"]
    ok_tracks = sum(f["tracks"] for f in r["instruments"]["families"])
    families = [f | {"share": f"{f['tracks'] / ok_tracks:.1%}"} for f in r["instruments"]["families"]]
    out = [
        f"# GigaMIDI data report {r['name']}",
        "",
        f"Generated {r['generated']} by `src/data_prep/report.py`. What the columns mean: "
        "[src/data_prep/README.md](../../src/data_prep/README.md).",
        "",
        f"- **Manifest version:** `{v['id']}` ({v['shards']} shards)",
        f"- **GigaMIDI revision:** `{v['revision']}`",
        f"- **Manifest code:** sha256 `{(v['code_sha256'] or '')[:12]}`",
        f"- **Settings:** max {v['settings']['max_bytes']:,} bytes, max {v['settings']['max_notes']:,} notes, "
        f"timeout {', '.join(f'{t} s' for t in v['timeouts'])}, limit {v['settings']['limit']}",
        "",
        "## Headline",
        "",
        f"- {s['files']:,} files, {ok_tracks:,} tracks with notes.",
        f"- **Guitar (programs 24–31): {est['guitar']['tracks']:,} tracks, ~{_m(est['guitar']['tokens'])} tokens, "
        f"~{_m(est['guitar']['unique_tokens'])} after exact dedup.** That's "
        f"{est['guitar']['vs_30m_target']:.1f}× the ~{_m(est['target_unique_tokens_30m'])} unique tokens a 30M model "
        f"wants, enough for ~{est['guitar']['supports_params'] / 1e6:,.0f}M params.",
        f"- All pitched tracks: ~{_m(est['all_pitched']['unique_tokens'])} unique tokens "
        f"({est['all_pitched']['vs_30m_target']:.1f}× the 30M target).",
        "- \"Guitar\" here means the GM program the file claims. 3B's labels will move tracks in and out.",
        "",
        "## Files by status",
        "",
        _table([{"status": k, "files": n, "share": f"{n / s['files']:.3%}"} for k, n in s["by_status"].items()],
               ["status", "files", "share"]),
        "",
        "Most common errors (digits replaced by N):",
        "",
        _table(s["errors"], ["status", "kind", "files"], {"kind": lambda x: f"`{x}`"}),
        "",
        "## Instruments",
        "",
        "Tracks with notes, by GM program family (drum-channel tracks apart):",
        "",
        _table(families, ["family", "tracks", "share", "notes"]),
        "",
        "Guitar tracks by program:",
        "",
        _table(r["instruments"]["guitar_programs"], ["program", "tracks", "notes"]),
        "",
        "Files by GigaMIDI's drum category:",
        "",
        _table(r["drum_types"], ["Type", "files"]),
        "",
        "## Played vs quantised",
        "",
        "Per track: GigaMIDI's NOMML (12 = played) against our `grid_share`. `velocity_std_0` counts "
        "tracks where every note has the same velocity, i.e. sequenced. NOMML is \"unknown\" where GigaMIDI's "
        "list doesn't have one entry per track.",
        "",
        "All tracks with notes:",
        "",
        _table(r["expressiveness"]["all"], ["nomml_band", "grid_band", "tracks", "velocity_std_0"]),
        "",
        "Guitar tracks:",
        "",
        _table(r["expressiveness"]["guitar"], ["nomml_band", "grid_band", "tracks", "velocity_std_0"]),
        "",
        "## Exact duplicates",
        "",
        "Same notes, ignoring TPQN, tempo and leading silence (see the README's hash section).",
        "",
        _table([{"what": k.replace("_", " "), **x} for k, x in d.items()],
               ["what", "items", "unique", "redundant", "groups_with_copies"]),
        "",
        "## Metadata coverage",
        "",
        f"Of {meta['files']:,} files: artist + title on {meta['artist_and_title']:,} "
        f"({meta['artist_and_title'] / meta['files']:.1%}), MusicBrainz ID on {meta['mbid']:,} "
        f"({meta['mbid'] / meta['files']:.1%}), a scraped style on {meta['style']:,} ({meta['style'] / meta['files']:.1%}).",
        "",
        _table(meta["top_styles"], ["style", "files"]),
        "",
        "## Token estimate",
        "",
        f"Tokens per note measured by encoding {sum(g['tracks'] for g in tok['groups'].values()):,} random tracks, "
        f"each on its own, with `{tok['tokenizer']}` (REMI + BPE, vocab {tok['vocab']:,}). "
        "That tokenizer was trained on guitar only, so the rate for other instruments is rougher.",
        "",
        _table([{"group": k, **g, "tokens_per_note": f"{g['tokens_per_note']:.2f}"} for k, g in tok["groups"].items()],
               ["group", "tracks", "notes", "tokens", "tokens_per_note"]),
        "",
        _table([{"corpus": k.replace("_", " "), **e, "tokens": _m(e["tokens"]), "unique_tokens": _m(e["unique_tokens"]),
                 "notes": _m(e["notes"]), "unique_notes": _m(e["unique_notes"])}
                for k, e in est.items() if isinstance(e, dict)],
               ["corpus", "tracks", "notes", "tokens", "unique_tracks", "unique_notes", "unique_tokens"]),
        "",
        "## Chinchilla check",
        "",
        f"Rule of thumb: ~{TOKENS_PER_PARAM} training tokens per parameter, of which up to {MAX_EPOCHS} passes can "
        f"repeat the same data. So a {TARGET_PARAMS // 1_000_000}M model wants ~{_m(est['target_unique_tokens_30m'])} "
        "unique tokens.",
        "",
        _table([{"corpus": k.replace("_", " "), "unique_tokens": _m(e["unique_tokens"]),
                 "vs_30m_target": f"{e['vs_30m_target']:.1f}×", "supports_params": f"~{e['supports_params'] / 1e6:,.0f}M"}
                for k, e in est.items() if isinstance(e, dict)],
               ["corpus", "unique_tokens", "vs_30m_target", "supports_params"]),
        "",
        "These are upper bounds: exact dedup only. Near-duplicates (3C) and quality filters will cut them further.",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------- entry point


def build_report(manifest: Path, raw: Path, tokenizer: Path, sample: int = 2000, seed: int = 0,
                 name: str = "v0") -> dict:
    m = load_manifest(manifest)
    meta = load_meta(raw)
    ok_files = m.filter(pl.col("status") == "ok").unique(["split", "shard", "file_index"])
    tracks = m.filter((pl.col("status") == "ok") & (pl.col("note_count") > 0))
    tpn = tokens_per_note(sample_tracks(tracks, sample, seed), raw, tokenizer)
    return {
        "name": name,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": manifest_version(manifest),
        "statuses": statuses(m),
        "instruments": instruments(tracks),
        "drum_types": drum_types(meta, ok_files),
        "expressiveness": expressiveness(tracks, meta),
        "duplicates": duplicates(ok_files, tracks),
        "metadata": metadata_coverage(meta),
        "tokens": tpn,
        "estimates": token_estimates(tracks, tpn),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--sample", type=int, default=2000, help="tracks per group to tokenize")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="writes <out>.md and <out>.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    r = build_report(args.manifest, args.raw, args.tokenizer, args.sample, args.seed, args.out.name.removeprefix("report-"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(r, indent=2, default=str) + "\n")
    args.out.with_suffix(".md").write_text(render(r))
    print(f"wrote {args.out.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
