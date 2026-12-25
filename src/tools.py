"""Query tools over the track database.
The same functions run on db/gt.sqlite (truth) and db/pred.sqlite (system),
which is how the evaluation gets its expected answers."""
import json
import math
import sqlite3
from pathlib import Path

ZONES = json.loads((Path(__file__).resolve().parent.parent / "zones.json").read_text())

# A track counts only if it lasts at least min_frames over the whole video.
LONG = ("track_id in (select track_id from tracks where video=? "
        "group by track_id having count(*)>=?)")


def _prep(db, video, t_start, t_end, min_seconds):
    con = sqlite3.connect(db)
    row = con.execute("select fps from videos where name=?", (video,)).fetchone()
    if row is None:
        raise ValueError(f"unknown video {video}")
    fps = float(row[0])
    f0 = 1 if t_start is None else math.ceil(t_start * fps) + 1
    f1 = 10**9 if t_end is None else math.ceil(t_end * fps)
    min_frames = max(1, math.ceil(min_seconds * fps))
    return con, fps, f0, f1, min_frames


def _zone(video, zone):
    try:
        return ZONES[video][zone]
    except KeyError:
        raise ValueError(f"no zone '{zone}' for {video}; zones exist for: {list(ZONES)}")


FOOT = "(x + w/2.0) between ? and ? and (y + h) between ? and ?"


def count_people(db, video, t_start=None, t_end=None, min_seconds=1.0):
    """Distinct people visible in the time window (seconds)."""
    con, fps, f0, f1, mf = _prep(db, video, t_start, t_end, min_seconds)
    q = f"select count(distinct track_id) from tracks where video=? and frame between ? and ? and {LONG}"
    return con.execute(q, (video, f0, f1, video, mf)).fetchone()[0]


def count_in_zone(db, video, zone, t_start=None, t_end=None, min_seconds=1.0):
    """Distinct people whose foot point is inside the zone at some moment in the window.
    Only meaningful on static-camera videos."""
    x1, y1, x2, y2 = _zone(video, zone)
    con, fps, f0, f1, mf = _prep(db, video, t_start, t_end, min_seconds)
    q = (f"select count(distinct track_id) from tracks where video=? and frame between ? and ? "
         f"and {FOOT} and {LONG}")
    return con.execute(q, (video, f0, f1, x1, x2, y1, y2, video, mf)).fetchone()[0]


def first_entry_time(db, video, zone, after_seconds=0.0, min_seconds=1.0):
    """Time (s) when the first NEW person steps into the zone at or after after_seconds.
    People already inside the zone at that moment are ignored."""
    x1, y1, x2, y2 = _zone(video, zone)
    con, fps, f0, f1, mf = _prep(db, video, after_seconds, None, min_seconds)
    q = (f"select min(frame) m from tracks where video=? and {FOOT} and {LONG} "
         f"group by track_id having m >= ? order by m limit 1")
    r = con.execute(q, (video, x1, x2, y1, y2, video, mf, f0)).fetchone()
    return None if r is None else round((r[0] - 1) / fps, 2)


def longest_track_seconds(db, video, min_seconds=1.0):
    """How long the person visible for the longest time is on screen, in seconds."""
    con, fps, f0, f1, mf = _prep(db, video, None, None, min_seconds)
    r = con.execute("select max(n) from (select count(*) n from tracks where video=? group by track_id)",
                    (video,)).fetchone()
    return None if r[0] is None else round(r[0] / fps, 2)


if __name__ == "__main__":
    vids = ["MOT17-05-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN"]
    print("count_people, whole video: gt vs pred, by minimum track length")
    for v in vids:
        for s in [0, 0.5, 1, 2, 4]:
            g = count_people("db/gt.sqlite", v, min_seconds=s)
            p = count_people("db/pred.sqlite", v, min_seconds=s)
            print(f"{v}  min {s:>3}s   gt={g:>3}  pred={p:>3}")
    v = "MOT17-09-FRCNN"
    print("\nzone queries on", v)
    for z in ZONES[v]:
        for s in [1, 2]:
            for name in ("gt", "pred"):
                db = f"db/{name}.sqlite"
                print(f"{z} min {s}s {name:>4}: people={count_in_zone(db, v, z, min_seconds=s):>3} "
                      f"first_entry_s={first_entry_time(db, v, z, min_seconds=s)}")