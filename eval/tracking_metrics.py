import argparse
from pathlib import Path

import numpy as np

# motmetrics still calls np.asfarray, which was removed in NumPy 2
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

import motmetrics as mm
import pandas as pd

GT_COLS = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
PR_COLS = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]


def load_gt(path):
    gt = pd.read_csv(path, header=None, names=GT_COLS)
    return gt[(gt.flag == 1) & (gt.cls == 1)]  # considered pedestrians only


def evaluate(gt, pred):
    acc = mm.MOTAccumulator(auto_id=True)
    for f in sorted(set(gt.frame) | set(pred.frame)):
        g = gt[gt.frame == f]
        p = pred[pred.frame == f]
        dist = mm.distances.iou_matrix(
            g[["x", "y", "w", "h"]].values,
            p[["x", "y", "w", "h"]].values,
            max_iou=0.5,
        )
        acc.update(g.id.values, p.id.values, dist)
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    a = ap.parse_args()

    names, accs = [], []
    for pred_file in sorted(a.pred_dir.glob("*.txt")):
        gt_file = a.gt_root / pred_file.stem / "gt" / "gt.txt"
        pred = pd.read_csv(pred_file, header=None, names=PR_COLS)
        accs.append(evaluate(load_gt(gt_file), pred))
        names.append(pred_file.stem)

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        metrics=["idf1", "mota", "num_switches", "num_misses",
                 "num_false_positives", "precision", "recall"],
        names=names,
    )
    print(mm.io.render_summary(summary, formatters=mh.formatters,
                               namemap=mm.io.motchallenge_metric_names))
