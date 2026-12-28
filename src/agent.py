"""Video search agent: an LLM answers questions by calling tools over the track database."""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

from groq import Groq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tools  # noqa: E402

DEFAULT_MODEL = "openai/gpt-oss-120b"
MIN_SECONDS = 2.0  # tracks shorter than this are ignored (chosen from the filter sweep)


def _spec(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


VIDEO = {"type": "string", "description": "Video name, e.g. MOT17-09-FRCNN"}
ZONE = {"type": "string", "description": "Zone name, e.g. zone_centre"}


def _secs(desc):
    return {"type": "number", "description": desc}


TOOL_SPECS = [
    _spec("count_people", "Number of distinct people visible in a video, optionally within a time window.",
          {"video": VIDEO, "t_start": _secs("Window start in seconds (optional)"),
           "t_end": _secs("Window end in seconds (optional)")}, ["video"]),
    _spec("count_in_zone", "Number of distinct people who stepped into a named zone, optionally within a time window. "
          "Only works on videos that have zones.",
          {"video": VIDEO, "zone": ZONE, "t_start": _secs("Window start in seconds (optional)"),
           "t_end": _secs("Window end in seconds (optional)")}, ["video", "zone"]),
    _spec("first_entry_time", "Time in seconds when the first NEW person steps into a zone at or after a given time.",
          {"video": VIDEO, "zone": ZONE, "after_seconds": _secs("Only look at entries from this time on (default 0)")},
          ["video", "zone"]),
    _spec("longest_track_seconds", "How long, in seconds, the longest-visible person stays on screen.",
          {"video": VIDEO}, ["video"]),
]

FUNCS = {
    "count_people": tools.count_people,
    "count_in_zone": tools.count_in_zone,
    "first_entry_time": tools.first_entry_time,
    "longest_track_seconds": tools.longest_track_seconds,
}


def run_tool(db, name, args):
    if name not in FUNCS:
        return f"error: unknown tool {name}"
    try:
        return FUNCS[name](db, min_seconds=MIN_SECONDS, **args)
    except Exception as e:  # return the error to the model so it can correct itself
        return f"error: {e}"


def system_prompt(db):
    con = sqlite3.connect(db)
    lines = []
    for name, fps, n in con.execute("select name, fps, n_frames from videos order by name"):
        zones = list(tools.ZONES.get(name, {}))
        extra = (f"zones: {', '.join(zones)}" if zones else
                 "no zones (moving camera, so only people counts and durations make sense)")
        lines.append(f"- {name}: {float(n) / float(fps):.1f} s long, {extra}")
    return (
        "You answer questions about pedestrian videos using tools over a database of tracked people. "
        "Always call a tool for any number or time; never guess. Times are in seconds from the start of the video. "
        "People counts come from an automatic tracker and are approximate; say so briefly when you give a count. "
        "If a question cannot be answered with the tools (for example clothing, behaviour, or zones on a "
        "moving-camera video), say so plainly instead of guessing. If the user does not name a video and "
        "several exist, ask which one.\nVideos:\n" + "\n".join(lines))


def ask(question, db="db/pred.sqlite", model=DEFAULT_MODEL, max_steps=6, api_key=None):
    client = Groq(api_key=api_key) if api_key else Groq()
    messages = [{"role": "system", "content": system_prompt(db)},
                {"role": "user", "content": question}]
    trace = []
    for _ in range(max_steps):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SPECS,
                                              tool_choice="auto", temperature=0)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return {"answer": msg.content, "calls": trace}
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = run_tool(db, tc.function.name, args)
            except json.JSONDecodeError:
                args, result = {}, "error: arguments were not valid JSON"
            trace.append({"name": tc.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    return {"answer": "(gave up after too many tool calls)", "calls": trace}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--db", default="db/pred.sqlite")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    out = ask(a.question, a.db, a.model)
    for c in out["calls"]:
        print("TOOL", c["name"], c["args"], "->", c["result"])
    print("\nANSWER:", out["answer"])