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
TOL = 1.0  # counts: +-1 person, times: +-1 second
SUFFIX = ("\n\nEnd your reply with a final line 'RESULT: <number>' (the number only, in seconds for times) "
          "or 'RESULT: none' if the question cannot be answered.")


def duration(video):
    n, fps = sqlite3.connect(GT).execute("select n_frames, fps from videos where name=?", (video,)).fetchone()
    return float(n) / float(fps)


def build_questions():
    qs = []

    def add(text, kind, fn, **kw):
        g = fn(GT, min_seconds=MS, **kw)
        p = fn(PRED, min_seconds=MS, **kw)
        if g is None:  # no true answer, skip
            return
        qs.append({"q": text, "kind": kind, "gt": g, "pred": p})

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
    return qs


def parse(answer):
    m = re.findall(r"RESULT:\s*\**\s*([-+]?\d+(?:\.\d+)?|none)", answer or "", flags=re.I)
    if not m:
        return "unparsed"
    return None if m[-1].lower() == "none" else float(m[-1])


def close(a, b):
    return (a is not None and b is not None and not isinstance(a, str) and not isinstance(b, str)
            and abs(a - b) <= TOL)


def run(question, model):
    err = ""
    for _ in range(3):
        try:
            return agent.ask(question + SUFFIX, db=PRED, model=model)
        except Exception as e:
            err = str(e)
            if "per day" in err:  # daily quota used up: retrying is pointless
                break
            time.sleep(10)
    return {"answer": f"ERROR: {err}", "calls": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=agent.DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0, help="run an evenly spaced sample of N questions")
    a = ap.parse_args()
    qs = build_questions()
    if a.limit:
        qs = qs[::max(1, len(qs) // a.limit)][:a.limit]

    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"eval_{a.model.replace('/', '_')}.json"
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
        out = run(item["q"], a.model)
        if out["answer"].startswith("ERROR:"):
            rows.append({**item, "got": None, "verdict": "api_error", "calls": [], "answer": out["answer"]})
            print(f"{i:>2}/{len(qs)} api_error      | {item['q']}")
            if "per day" in out["answer"]:
                print("\nDaily request limit reached. Stopping; re-run later and finished questions are kept.")
                break
            continue
        got = parse(out["answer"])
        if item["kind"] == "refuse":
            verdict = "correct" if got is None else "wrong_refusal"
        elif close(got, item["gt"]):
            verdict = "correct"
        elif close(got, item["pred"]):
            verdict = "tracker_error"
        else:
            verdict = "agent_error"
        rows.append({**item, "got": got, "verdict": verdict, "calls": out["calls"], "answer": out["answer"]})
        print(f"{i:>2}/{len(qs)} {verdict:<14} got={got} gt={item['gt']} pred={item['pred']} | {item['q']}")
        time.sleep(1)

    path.write_text(json.dumps(rows, indent=2))
    valid = [r for r in rows if r["verdict"] != "api_error"]
    num = [r for r in valid if r["kind"] != "refuse"]
    ref = [r for r in valid if r["kind"] == "refuse"]
    n = max(1, len(num))
    cnt = lambda v: sum(r["verdict"] == v for r in num)
    ceiling = sum(close(r["pred"], r["gt"]) for r in num)
    print(f"\nmodel: {a.model}")
    print(f"questions without a valid answer (API errors or not run): {len(qs) - len(valid)}")
    print(f"answerable questions scored: {len(num)}")
    print(f"  correct:        {cnt('correct'):>3}  ({100 * cnt('correct') / n:.0f}%)")
    print(f"  tracker errors: {cnt('tracker_error'):>3}")
    print(f"  agent errors:   {cnt('agent_error'):>3}")
    print(f"  ceiling (perfect agent on these tracks): {ceiling}  ({100 * ceiling / n:.0f}%)")
    print(f"unanswerable questions scored: {len(ref)}, correctly refused: {sum(r['verdict'] == 'correct' for r in ref)}")
    print("saved", path)


if __name__ == "__main__":
    main()