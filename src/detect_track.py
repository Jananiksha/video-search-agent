import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def run(seq_dir: Path, tracker: str, out_file: Path, model_name: str, imgsz: int) -> None:
    # fresh model per sequence so the tracker state starts clean
    model = YOLO(model_name)
    frames = sorted((seq_dir / "img1").glob("*.jpg"))
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w") as f:
        for i, path in enumerate(frames, start=1):
            frame = cv2.imread(str(path))
            res = model.track(
                frame,
                persist=True,
                tracker=f"{tracker}.yaml",
                classes=[0],      # MOT17 annotates pedestrians only
                conf=0.1,
                imgsz=imgsz,
                verbose=False,
            )[0]
            if res.boxes.id is None:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, c in zip(boxes, ids, confs):
                # MOT format: frame, id, left, top, width, height, conf, -1, -1, -1
                f.write(f"{i},{tid},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},{c:.3f},-1,-1,-1\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, type=Path)
    ap.add_argument("--tracker", choices=["bytetrack", "botsort"], required=True)
    ap.add_argument("--out", default=Path("outputs"), type=Path)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    out = a.out / a.tracker / f"{a.seq.name}.txt"
    run(a.seq, a.tracker, out, a.model, a.imgsz)
    print("wrote", out)
