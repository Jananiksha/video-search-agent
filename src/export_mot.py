"""Write one video of a track database back out in MOT prediction format."""
import argparse
import sqlite3
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
con = sqlite3.connect(a.db)
rows = con.execute("select frame, track_id, x, y, w, h, conf from tracks where video=? "
                   "order by frame, track_id", (a.video,)).fetchall()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    for fr, tid, x, y, w, h, c in rows:
        f.write(f"{fr},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{c:.4f},-1,-1,-1\n")
print(f"wrote {len(rows)} rows to {a.out}")