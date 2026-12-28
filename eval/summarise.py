"""Print the summary of saved evaluation runs without calling any API."""
import json
from pathlib import Path

import run_eval

total = len(run_eval.build_questions())
for path in sorted(Path("results").glob("eval_*.json")):
    print(path.name)
    run_eval.print_summary(json.loads(path.read_text()), total)
    print()