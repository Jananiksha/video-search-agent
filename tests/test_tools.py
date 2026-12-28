import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tools  # noqa: E402

V = "MOT17-09-FRCNN"


def make_db(path):
    con = sqlite3.connect(path)
    con.execute("create table videos(name text, fps real, width int, height int, n_frames int)")
    con.execute("create table tracks(video text, track_id int, frame int, x real, y real, w real, h real, conf real)")
    con.execute("insert into videos values (?,?,?,?,?)", (V, 10.0, 1920, 1080, 100))
    rows = []
    for f in range(1, 31):  # track 1: 3 s long, enters zone_centre at frame 11
        rows.append((V, 1, f, 1200 if f >= 11 else 100, 700, 20, 100, 0.9))
    for f in range(1, 6):  # track 2: a 0.5 s flicker
        rows.append((V, 2, f, 100, 700, 20, 100, 0.5))
    con.executemany("insert into tracks values (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.sqlite")
    make_db(path)
    return path


def test_min_seconds_removes_flicker(db):
    assert tools.count_people(db, V, min_seconds=0) == 2
    assert tools.count_people(db, V, min_seconds=1) == 1


def test_zone_uses_foot_point_and_window(db):
    assert tools.count_in_zone(db, V, "zone_centre", min_seconds=1) == 1
    assert tools.count_in_zone(db, V, "zone_centre", t_end=0.5, min_seconds=1) == 0


def test_first_entry_time(db):
    assert tools.first_entry_time(db, V, "zone_centre", min_seconds=1) == 1.0
    assert tools.first_entry_time(db, V, "zone_centre", after_seconds=2, min_seconds=1) is None


def test_unknown_zone_is_an_error(db):
    with pytest.raises(ValueError):
        tools.count_in_zone(db, V, "nope")