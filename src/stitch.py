"""Track stitching: merge track fragments that probably belong to the same person.
Track B is linked after track A when A ends shortly before B starts, B starts near where A
ended, and the box sizes are similar. Links are chosen greedily by cost, and each track gets
at most one predecessor and one successor."""
import argparse
import math
import shutil
import sqlite3
from collections import defaultdict


def stitch_video(tracks, fps, max_gap_s, max_dist):
    """tracks: {track_id: [(frame, x, y, w, h), ...] sorted by frame}. Returns {old_id: new_id}."""
    info = {tid: {"start": r[0][0], "end": r[-1][0], "first": r[0], "last": r[-1]} for tid, r in tracks.items()}
    max_gap = max_gap_s * fps
    cands = []
    for ida, A in info.items():
        for idb, B in info.items():
            if ida == idb:
                continue
            gap = B["start"] - A["end"]
            if gap < 1 or gap > max_gap:
                continue
            ax, ay, aw, ah = A["last"][1:]
            bx, by, bw, bh = B["first"][1:]
            if ah <= 0 or bh <= 0:
                continue
            h = (ah + bh) / 2.0
            dist = math.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2)) / h
            ratio = bh / ah
            if dist > max_dist * (1 + gap / fps) or not 0.6 <= ratio <= 1.7:
                continue
            cands.append((dist + abs(math.log(ratio)), ida, idb))
    cands.sort()
    nxt, prv = {}, {}
    for _, ida, idb in cands:
        if ida in nxt or idb in prv:
            continue
        nxt[ida], prv[idb] = idb, ida
    mapping = {}
    for tid in info:
        if tid in prv:
            continue
        cur = tid
        while True:
            mapping[cur] = tid
            if cur not in nxt:
                break
            cur = nxt[cur]
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/pred.sqlite")
    ap.add_argument("--out", default="db/pred_stitched.sqlite")
    ap.add_argument("--max-gap", type=float, default=2.0, help="largest gap to bridge, in seconds")
    ap.add_argument("--max-dist", type=float, default=1.0, help="largest jump, in box heights")
    a = ap.parse_args()
    shutil.copyfile(a.db, a.out)
    con = sqlite3.connect(a.out)
    for name, fps in con.execute("select name, fps from videos").fetchall():
        tracks = defaultdict(list)
        q = "select track_id, frame, x, y, w, h from tracks where video=? order by track_id, frame"
        for tid, f, x, y, w, h in con.execute(q, (name,)):
            tracks[tid].append((f, x, y, w, h))
        mapping = stitch_video(tracks, float(fps), a.max_gap, a.max_dist)
        con.executemany("update tracks set track_id=? where video=? and track_id=?",
                        [(new, name, old) for old, new in mapping.items() if new != old])
        print(f"{name}: {len(tracks)} tracks -> {len(set(mapping.values()))}")
    con.commit()
    con.close()


if __name__ == "__main__":
    main()