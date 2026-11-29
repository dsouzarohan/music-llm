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
