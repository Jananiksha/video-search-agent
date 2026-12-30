# Video search agent

An LLM answers natural-language questions about pedestrian videos by calling tools over a database of tracked people. The evaluation separates **tracker errors** (the database was wrong) from **agent errors** (the LLM misused correct data), so a wrong answer can be traced to its cause.

**Main finding:** on 56 questions, the agent made **zero agent errors** with both `gpt-oss-120b` and `gpt-oss-20b`. Every wrong answer came from the tracker. The best the agent could do on the raw tracks was 22 of 50 answerable questions, and it reached that ceiling.

## How it works

```
MOT17 video -> YOLOv8n + BoT-SORT -> SQLite (tracks) -> tools -> LLM agent -> answer
```

- `src/detect_track.py` runs the detector and tracker, `src/index.py` loads the tracks into SQLite.
- `src/tools.py` has four tools: `count_people`, `count_in_zone`, `first_entry_time`, `longest_track_seconds`. Tracks shorter than 2 s are ignored. Zone membership uses the foot point of each box. Zones exist only for MOT17-09, the static-camera sequence.
- `src/agent.py` lets the model call tools (Groq, default `openai/gpt-oss-120b`, up to 6 steps). It refuses questions the tools cannot answer, such as clothing colour.
- `src/api.py` is a FastAPI service, `src/app.py` a Streamlit demo (bring your own Groq key, plus saved answers), and a Dockerfile and CI workflow (pytest, docker build and smoke test, no LLM key needed).

Videos used: MOT17-05 (14 fps, 59.8 s, moving camera), MOT17-09 (30 fps, 17.5 s, static), MOT17-10 (30 fps, 21.8 s).

## Evaluation design

- 56 questions: 36 single-step (counts and times over windows), 14 multi-step (comparisons and differences that combine tool calls), 6 that cannot be answered and must be refused.
- Correct answers are computed from the ground-truth tracks with the same tools. Numbers are correct within +/-1 person or +/-1 s, labels must match exactly.
- Each wrong answer is classed `tracker_error` if the agent's answer matches what the tools return on the predicted tracks, otherwise `agent_error`.
- **Ceiling** is the number of questions a perfect agent would get right on that database.
- Answers that failed because of API limits are recorded as `api_error`, excluded from scoring, and rerun later.

## Results

Both models, all 56 questions answered and scored.

| Tracks | Single-step (36) | Multi-step (14) | Refusals (6) | Agent errors |
|---|---|---|---|---|
| Raw | 15 correct (42%) | 7 correct (50%) | 6 of 6 | 0 |
| Stitched | 16 correct (44%) | 9 correct (64%) | 6 of 6 | 0 |

- `gpt-oss-120b` and `gpt-oss-20b` scored identically on every question, on both databases. In every row, correct equals ceiling. **This test cannot tell the two models apart**: every question needs one tool or a simple combination, and the tool output decides the answer.
- The tracker is the bottleneck. On the raw tracks, 28 of 50 answerable questions are wrong because the database is wrong.

### Why the tracker is wrong

Tracking quality on the three sequences, using py-motmetrics (a simplified evaluation, not comparable to official TrackEval numbers):

| Sequence | Distinct tracks, predicted vs ground truth | IDF1 raw | ID switches raw |
|---|---|---|---|
| MOT17-05 | 154 vs 133 | 60.7 | 62 |
| MOT17-09 | 89 vs 26 | 48.2 | 45 |
| MOT17-10 | 134 vs 57 | 51.8 | 76 |

- On 05 and 10 the detector misses about 40% of people, so counts come out too low and the longest visible person is cut short.
- On 09 the tracker breaks people into many IDs, so counts come out too high.
- The same small detector (YOLOv8n) is used throughout. A larger one would help, and is not tested here.

### Track stitching

A greedy post-processing step (`src/stitch.py`) links track fragments by time gap, distance and box-height ratio. Setting A (gap 1 s, distance 0.75 box heights) was chosen by best average IDF1 on the three sequences, with the rule fixed before looking at question results.

| | IDF1 raw | IDF1 stitched | ID switches raw | ID switches stitched |
|---|---|---|---|---|
| MOT17-05 | 60.7 | 56.7 | 62 | 52 |
| MOT17-09 | 48.2 | 47.7 | 45 | 36 |
| MOT17-10 | 51.8 | 57.9 | 76 | 61 |
| MOT17-04 (held out) | 55.1 | 57.7 | 129 | 105 |

Effect on question answers (120b and 20b behave the same): **5 questions gained, 2 lost**, 22 to 25 correct out of 50.

- Gained: three duration questions (longest visible person) and two on MOT17-09, the sequence with the worst fragmentation.
- Lost: two counts (MOT17-10 whole-video 48 to 41 against a truth of 48, and MOT17-09 first 5 s 11 to 13 against 11). The raw 48 on MOT17-10 was only right because two errors cancelled.
- Among questions wrong both before and after, the stitched answer moved **further from the truth 12 times and closer 6 times**. Stitching repairs fragmentation but cannot recover people the detector missed, and it lowers counts that were already too low.

Honest reading: stitching helps continuity-dependent questions and hurts counts where the detector undercounts. The net gain of 3 questions in 50 is too small to call significant. The default database stays the raw tracks.

## Limitations

- Three sequences for questions, one extra held-out sequence (MOT17-04) checked for tracking metrics only. Setting A was chosen on the same sequences the questions come from.
- 56 questions written by one person, mostly single-tool. They do not separate model quality.
- Zone questions exist for one sequence only.
- Simplified tracking metrics, not official TrackEval.
- Groq's free tier allows 100 requests per day per model, which shaped how the evaluation was run (resumable results files).

## Run it

```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements-app.txt
$env:GROQ_API_KEY = "your-key"          # type it yourself, never commit it

python src/agent.py "How many people appear in MOT17-09-FRCNN?"
python -m uvicorn api:app --app-dir src --port 8000   # API: /health /videos /ask
python -m streamlit run src/app.py                    # demo
python -m pytest -q                                   # tests
```

Reproduce the evaluation (needs MOT17 train data):

```powershell
python eval/run_eval.py                                   # raw tracks, default model
python eval/run_eval.py --pred-db db/stitch_a.sqlite      # stitched tracks
python eval/run_eval.py --model openai/gpt-oss-20b
python eval/summarise.py                                  # prints all result files
python eval/compare.py                                    # raw vs stitched, per question
python eval/ceiling.py --pred-db db/pred.sqlite           # ceiling, no API calls
```

Docker: `docker build -t video-search-agent .` then `docker run -p 8000:8000 -e GROQ_API_KEY=... video-search-agent`.

## Licence and data

Code is released under AGPL-3.0, because it uses Ultralytics (AGPL-3.0). The MOT17 dataset is licensed for non-commercial research use and is not included. Only the predicted-track database `db/pred.sqlite` is shipped.