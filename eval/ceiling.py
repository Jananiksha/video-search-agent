"""How many evaluation questions would a perfect agent answer correctly on a given
predicted-tracks database? No API calls."""
import argparse

import run_eval

ap = argparse.ArgumentParser()
ap.add_argument("--pred-db", default="db/pred.sqlite")
a = ap.parse_args()
run_eval.PRED = a.pred_db
qs = [q for q in run_eval.build_questions() if q["kind"] != "refuse"]
for name, kinds in [("single-step", ("count", "time")), ("multi-step", ("multi",))]:
    g = [q for q in qs if q["kind"] in kinds]
    ok = sum(run_eval.match(q["pred"], q["gt"]) for q in g)
    print(f"{a.pred_db}  {name}: {ok}/{len(g)} ({100 * ok / len(g):.0f}%)")