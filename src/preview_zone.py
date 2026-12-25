import argparse
import json
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--seq", required=True, type=Path)
ap.add_argument("--frame", type=int, default=1)
ap.add_argument("--zones", type=Path, default=Path("zones.json"))
a = ap.parse_args()

img = cv2.imread(str(a.seq / "img1" / f"{a.frame:06d}.jpg"))
h, w = img.shape[:2]
for x in range(0, w, 100):
    cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
    cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
for y in range(0, h, 100):
    cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
    cv2.putText(img, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

zones = json.loads(a.zones.read_text()).get(a.seq.name, {}) if a.zones.exists() else {}
for name, (x1, y1, x2, y2) in zones.items():
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(img, name, (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

out = Path("previews")
out.mkdir(exist_ok=True)
path = out / f"{a.seq.name}_{a.frame}.png"
cv2.imwrite(str(path), img)
print(path)
