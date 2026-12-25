import argparse
import configparser
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    name TEXT PRIMARY KEY, fps REAL, width INTEGER, height INTEGER, n_frames INTEGER);
CREATE TABLE IF NOT EXISTS tracks (
    video TEXT, track_id INTEGER, frame INTEGER,
    x REAL, y REAL, w REAL, h REAL, conf REAL);
CREATE INDEX IF NOT EXISTS idx_tracks ON tracks (video, track_id, frame);
"""

GT_COLS = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
PR_COLS = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]


def load_tracks(source, seq_dir, pred_file):
    if source == "gt":
        df = pd.read_csv(seq_dir / "gt" / "gt.txt", header=None, names=GT_COLS)
        df = df[(df.flag == 1) & (df.cls == 1)].assign(conf=1.0)
    else:
        df = pd.read_csv(pred_file, header=None, names=PR_COLS)
    return df[["frame", "id", "x", "y", "w", "h", "conf"]].rename(columns={"id": "track_id"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, type=Path)
    ap.add_argument("--source", choices=["gt", "pred"], required=True)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--db", required=True, type=Path)
    a = ap.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read(a.seq / "seqinfo.ini")
    s = cfg["Sequence"]
    name = a.seq.name

    tracks = load_tracks(a.source, a.seq, a.pred)
    tracks.insert(0, "video", name)

    a.db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(a.db)
    con.executescript(SCHEMA)
    con.execute("DELETE FROM tracks WHERE video = ?", (name,))
    con.execute("DELETE FROM videos WHERE name = ?", (name,))
    con.execute(
        "INSERT INTO videos VALUES (?, ?, ?, ?, ?)",
        (name, float(s["framerate"]), int(s["imwidth"]), int(s["imheight"]), int(s["seqlength"])),
    )
    tracks.to_sql("tracks", con, if_exists="append", index=False)
    con.commit()
    con.close()
    print(name, a.source, len(tracks), "rows ->", a.db)
