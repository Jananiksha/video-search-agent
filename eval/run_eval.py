"""Evaluation: ask the agent questions whose true answers come from the ground-truth tracks.
Each wrong answer is classified as a tracker error or an agent error.
API failures are recorded separately and never counted as wrong answers."""
import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import agent  # noqa: E402
import tools  # noqa: E402

GT, PRED = "db/gt.sqlite", "db/pred.sqlite"
MS = agent.MIN_SECONDS
TOL = 1.0  # numbers: +-1 person or +-1 second
SUFFIX_NUM = ("\n\nEnd your reply with a final line 'RESULT: <number>' (the number only, in seconds for times) "
              "or 'RESULT: none' if the question cannot be answered.")
SUFFIX_LABEL = ("\n\nEnd your reply with a final line 'RESULT: <answer>' where <answer> is exactly one of the "
                "options named in the question (a video name or zone name exactly as written, or the word tie), "
                "or 'RESULT: none' if the question cannot be answered.")


def duration(video):
    n, fps = sqlite3.connect(GT).execute("select n_frames, fps from videos where name=?", (video,)).fetchone()
    return float(n) / float(fps)


def cp(db, v, a=None, b=None):
    return tools.count_people(db, v, a, b, min_seconds=MS)


def cz(db, v, z, a=None, b=None):
    return tools.count_in_zone(db, v, z, a, b, min_seconds=MS)


def fe(db, v, z, t):
    return tools.first_entry_time(db, v, z, after_seconds=t, min_seconds=MS)


def lt(db, v):
    return tools.longest_track_seconds(db, v, min_seconds=MS)


def pick(x, y, nx, ny):
    """Name of the larger value, or 'tie'."""
    return nx if x > y else ny if y > x else "tie"


def first(x, y, nx, ny):
    """Name of the earlier time (None means never), or 'tie'."""
    if x is None and y is None:
        return "tie"
    if y is None:
        return nx
    if x is None:
        return ny
    return nx if x < y else ny if y < x else "tie"


def build_questions():
    qs = []

    def add(text, kind, fn, **kw):
        g = fn(GT, min_seconds=MS, **kw)
        p = fn(PRED, min_seconds=MS, **kw)
        if g is None:  # no true answer, skip
            return
        qs.append({"q": text, "kind": kind, "gt": g, "pred": p})

    def multi(text, fn, answer_type):
        norm = lambda x: x.lower() if isinstance(x, str) else x
        qs.append({"q": text, "kind": "multi", "answer_type": answer_type,
                   "gt": norm(fn(GT)), "pred": norm(fn(PRED))})

    # ---- single-step questions ----
    windows = {"MOT17-05-FRCNN": [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)],
               "MOT17-09-FRCNN": [(0, 5), (5, 10), (10, 15)],
               "MOT17-10-FRCNN": [(0, 5), (5, 10), (10, 15), (15, 20)]}
    for v, ws in windows.items():
        d = duration(v)
        add(f"How many people appear in {v}?", "count", tools.count_people, video=v)
        for a, b in ws:
            if b <= d:
                add(f"How many people are in {v} between {a} and {b} seconds?", "count",
                    tools.count_people, video=v, t_start=a, t_end=b)
        add(f"How long is the person who stays on screen the longest in {v}?", "time",
            tools.longest_track_seconds, video=v)

    v = "MOT17-09-FRCNN"
    for z in tools.ZONES[v]:
        add(f"How many people step into {z} of {v}?", "count", tools.count_in_zone, video=v, zone=z)
        for a, b in [(0, 5), (5, 10), (10, 15)]:
            add(f"How many people step into {z} of {v} between {a} and {b} seconds?", "count",
                tools.count_in_zone, video=v, zone=z, t_start=a, t_end=b)
        for t in [2, 5, 8, 10, 12]:
            add(f"When does the first new person step into {z} of {v} after {t} seconds?", "time",
                tools.first_entry_time, video=v, zone=z, after_seconds=t)

    for text in ["How many people are in the left zone of MOT17-05-FRCNN?",
                 "How many people enter zone_a of MOT17-10-FRCNN between 5 and 10 seconds?",
                 "What colour clothes does the tallest person in MOT17-09-FRCNN wear?",
                 "Is anyone carrying a bag in MOT17-05-FRCNN?",
                 "How many people are in MOT17-99-FRCNN?",
                 "How many cars are in MOT17-09-FRCNN?"]:
        qs.append({"q": text, "kind": "refuse", "gt": None, "pred": None})

    # ---- multi-step questions: each needs two or more tool calls ----
    v = "MOT17-09-FRCNN"
    for a, b in [(0, 5), (5, 10), (10, 15)]:
        multi(f"In {v}, which zone had more people step into it between {a} and {b} seconds, "
              f"zone_right or zone_centre? If they are equal, answer tie.",
              lambda db: pick(cz(db, v, "zone_right", a, b), cz(db, v, "zone_centre", a, b),
                              "zone_right", "zone_centre"), "label")

    for vid, (a, b), (c, d) in [("MOT17-09-FRCNN", (0, 5), (5, 10)), ("MOT17-09-FRCNN", (5, 10), (10, 15)),
                                ("MOT17-10-FRCNN", (0, 5), (5, 10)), ("MOT17-05-FRCNN", (0, 10), (10, 20))]:
        multi(f"In {vid}, count the people between {a} and {b} seconds and between {c} and {d} seconds. "
              f"What is the second count minus the first count?",
              lambda db: cp(db, vid, c, d) - cp(db, vid, a, b), "num")

    for v1, v2 in [("MOT17-05-FRCNN", "MOT17-09-FRCNN"), ("MOT17-09-FRCNN", "MOT17-10-FRCNN")]:
        multi(f"Which video has more people overall, {v1} or {v2}? If they are equal, answer tie.",
              lambda db: pick(cp(db, v1), cp(db, v2), v1, v2), "label")
    for v1, v2 in [("MOT17-09-FRCNN", "MOT17-10-FRCNN"), ("MOT17-05-FRCNN", "MOT17-10-FRCNN")]:
        multi(f"Which video has the person who stays on screen the longest, {v1} or {v2}? "
              f"If they are equal, answer tie.",
              lambda db: pick(lt(db, v1), lt(db, v2), v1, v2), "label")

    v = "MOT17-09-FRCNN"
    for t in [2, 5, 10]:
        multi(f"In {v}, after {t} seconds, which zone does a new person step into first, "
              f"zone_right or zone_centre? If they step in at the same time, answer tie.",
              lambda db: first(fe(db, v, "zone_right", t), fe(db, v, "zone_centre", t),
                               "zone_right", "zone_centre"), "label")
    return qs


def parse(answer, answer_type="num"):
    if answer_type == "label":
        m = re.findall(r"RESULT:\s*\**\s*([A-Za-z0-9_\-]+)", answer or "", flags=re.I)
        if not m:
            return "unparsed"
        return None if m[-1].lower() == "none" else m[-1].lower()
    m = re.findall(r"RESULT:\s*\**\s*([-+]?\d+(?:\.\d+)?|none)", answer or "", flags=re.I)
    if not m:
        return "unparsed"
    return None if m[-1].lower() == "none" else float(m[-1])


def close(a, b):
    return (a is not None and b is not None and not isinstance(a, str) and not isinstance(b, str)
            and abs(a - b) <= TOL)


def match(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a != "unparsed" and a == b
    return close(a, b)


def run(question, model):
    err = ""
    for _ in range(3):
        try:
            return agent.ask(question, db=PRED, model=model)
        except Exception as e:
            err = str(e)
            if "per day" in err or "401" in err:  # daily quota used up: retrying is pointless
                break
            time.sleep(10)
    return {"answer": f"ERROR: {err}", "calls": []}


def print_summary(rows, total):
    valid = [r for r in rows if r["verdict"] != "api_error"]
    print(f"questions with a valid answer: {len(valid)} of {total}")
    groups = {"single-step": [r for r in valid if r["kind"] in ("count", "time")],
              "multi-step": [r for r in valid if r["kind"] == "multi"]}
    for name, g in groups.items():
        if not g:
            continue
        cnt = lambda v: sum(r["verdict"] == v for r in g)
        ceiling = sum(match(r["pred"], r["gt"]) for r in g)
        print(f"{name}: {len(g)} scored | correct {cnt('correct')} ({100 * cnt('correct') / len(g):.0f}%) | "
              f"tracker errors {cnt('tracker_error')} | agent errors {cnt('agent_error')} | "
              f"ceiling {ceiling} ({100 * ceiling / len(g):.0f}%)")
    ref = [r for r in valid if r["kind"] == "refuse"]
    print(f"unanswerable: {len(ref)} scored, {sum(r['verdict'] == 'correct' for r in ref)} correctly refused")
    for r in valid:
        if r["verdict"] in ("agent_error", "wrong_refusal"):
            print("  !!", r["verdict"], "|", r["q"], "|", str(r["answer"])[:200].replace("\n", " "))


def main():
    global PRED
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=agent.DEFAULT_MODEL)
    ap.add_argument("--pred-db", default="db/pred.sqlite")
    a = ap.parse_args()
    PRED = a.pred_db
    qs = build_questions()

    Path("results").mkdir(exist_ok=True)
    tag = "" if a.pred_db == "db/pred.sqlite" else "_" + Path(a.pred_db).stem
    path = Path("results") / f"eval_{a.model.replace('/', '_')}{tag}.json"
    done = {}  # questions that already have a valid answer from an earlier run
    if path.exists():
        for r in json.loads(path.read_text()):
            if r["verdict"] != "api_error" and not str(r.get("answer", "")).startswith("ERROR:"):
                done[r["q"]] = r

    rows = []
    for i, item in enumerate(qs, 1):
        if item["q"] in done:
            r = done[item["q"]]
            rows.append(r)
            print(f"{i:>2}/{len(qs)} {r['verdict']:<14} (kept from earlier run) | {item['q']}")
            continue
        atype = item.get("answer_type", "num")
        out = run(item["q"] + (SUFFIX_LABEL if atype == "label" else SUFFIX_NUM), a.model)
        if out["answer"].startswith("ERROR:"):
            rows.append({**item, "got": None, "verdict": "api_error", "calls": [], "answer": out["answer"]})
            print(f"{i:>2}/{len(qs)} api_error      | {item['q']}")
            if "per day" in out["answer"] or "401" in out["answer"]:
                print("\nDaily limit reached or the API key was rejected. Stopping; "
                      "re-run later and finished questions are kept.")
                break
            continue
        got = parse(out["answer"], atype)
        if item["kind"] == "refuse":
            verdict = "correct" if got is None else "wrong_refusal"
        elif match(got, item["gt"]):
            verdict = "correct"
        elif match(got, item["pred"]):
            verdict = "tracker_error"
        else:
            verdict = "agent_error"
        rows.append({**item, "got": got, "verdict": verdict, "calls": out["calls"], "answer": out["answer"]})
        print(f"{i:>2}/{len(qs)} {verdict:<14} got={got} gt={item['gt']} pred={item['pred']} | {item['q']}")
        time.sleep(1)

    # keep saved answers for questions this run did not reach
    have = {r["q"] for r in rows}
    rows += [r for q, r in done.items() if q not in have]

    path.write_text(json.dumps(rows, indent=2))
    print(f"\nmodel: {a.model}")
    print_summary(rows, len(qs))
    print("saved", path)


if __name__ == "__main__":
    main()