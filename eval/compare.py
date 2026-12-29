"""List every question whose verdict differs between raw and stitched tracks.
No API calls. Usage: python eval/compare.py [model_tag]"""
import json
import sys

tag = sys.argv[1] if len(sys.argv) > 1 else "openai_gpt-oss-120b"
raw = {r["q"]: r for r in json.load(open(f"results/eval_{tag}.json"))}
stitched = {r["q"]: r for r in json.load(open(f"results/eval_{tag}_stitch_a.json"))}

better = worse = same_verdict_closer = same_verdict_further = 0
print(f"model: {tag}\n")
for q, s in stitched.items():
    r = raw.get(q)
    if r is None or "api_error" in (r["verdict"], s["verdict"]):
        continue
    if r["verdict"] != s["verdict"]:
        if s["verdict"] == "correct":
            better += 1
            label = "GAINED"
        elif r["verdict"] == "correct":
            worse += 1
            label = "LOST  "
        else:
            label = "CHANGED"
        print(f"{label} | truth {s['gt']} | raw {r['got']} | stitched {s['got']} | {q}")
    else:
        # same verdict: did a wrong numeric answer move toward or away from truth?
        try:
            dr, ds = abs(r["got"] - r["gt"]), abs(s["got"] - s["gt"])
        except (TypeError, ValueError):
            continue
        if ds < dr:
            same_verdict_closer += 1
        elif ds > dr:
            same_verdict_further += 1

print(f"\ngained {better}, lost {worse}")
print(f"unchanged verdict but closer to truth: {same_verdict_closer}, further: {same_verdict_further}")