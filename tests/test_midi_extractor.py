import time

from src.utils import midi_extractor as mx


def test_hung_song_times_out_and_is_skipped_on_resume(tmp_path, monkeypatch):
    """A song that never returns is logged as timeout_error after --song-timeout, then the next song
    runs; resume treats timeout_error as done."""
    (tmp_path / "Artist").mkdir()
    for name in ("hangs.mid", "fine.mid"):
        (tmp_path / "Artist" / name).write_bytes(b"")
    monkeypatch.setattr(mx, "BASE_MUSIC_PATH", tmp_path)

    processed, logged = [], []

    def fake_process_song(artist_name, midi_file_name, resume_status, midi_output_dir):
        if midi_file_name == "hangs.mid":
            time.sleep(60)
        processed.append(midi_file_name)

    monkeypatch.setattr(mx, "process_song", fake_process_song)
    monkeypatch.setattr(mx, "log_track_result", lambda **row: logged.append(row))

    start = time.monotonic()
    mx.process_artist("Artist", resume_status={}, midi_output_dir=tmp_path, song_timeout=1)
    assert time.monotonic() - start < 10
    assert processed == ["fine.mid"]
    assert [(r["song_file"], r["status"]) for r in logged] == [("hangs.mid", "timeout_error")]
    assert "timeout_error" in mx.DONE_STATUSES and "no_guitar_tracks_error" in mx.DONE_STATUSES


def _fake_part(instrument_name, written):
    instrument = mx.m21.instrument.Instrument()
    instrument.instrumentName = instrument_name

    class Part:
        partName = instrument_name

        def getElementsByClass(self, cls):
            return [instrument]

        def write(self, fmt, fp):
            written.append(fp.name)

    return Part()


def _process(tmp_path, monkeypatch, parts):
    (tmp_path / "Artist").mkdir()
    (tmp_path / "Artist" / "song.mid").write_bytes(b"")
    monkeypatch.setattr(mx, "BASE_MUSIC_PATH", tmp_path)
    monkeypatch.setattr(mx.m21.converter, "parse", lambda path: type("Score", (), {})())
    monkeypatch.setattr(mx.m21.instrument, "partitionByInstrument", lambda midi: parts)
    logged = []
    monkeypatch.setattr(mx, "log_track_result", lambda **row: logged.append(row))
    mx.process_song("Artist", "song.mid", resume_status={}, midi_output_dir=tmp_path)
    return [(r["song_file"], r["status"]) for r in logged]


def test_song_is_logged_once_after_all_parts(tmp_path, monkeypatch):
    """Drums before the guitar: one success row for the song, written after every part is handled."""
    written = []
    parts = type("Parts", (), {"parts": [_fake_part("Drums", written), _fake_part("Electric Guitar", written)]})()
    assert _process(tmp_path, monkeypatch, parts) == [("song.mid", "success")]
    assert written == ["Artist_song_Electric_Guitar.mid"]


def test_song_without_instrument_partition_is_logged_as_no_guitar(tmp_path, monkeypatch):
    assert _process(tmp_path, monkeypatch, None) == [("song.mid", "no_guitar_tracks_error")]
