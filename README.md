# video-search-agent

# Video Search Agent

An agent that answers questions about video by querying a database of object tracks. The agent never sees pixels, so its answers are only as good as the tracks. This project measures that dependence.

Status: version 1 in progress. The tracking comparison is finished. The track database, the agent and the question set are next.

## Setup

Detector: YOLOv8n (COCO weights, pedestrians only, confidence threshold 0.1). Trackers: ByteTrack and BoT-SORT with default Ultralytics settings. Data: MOT17 training sequences 05, 09 and 10 (FRCNN variant, images only). Each result below is a single run. Evaluation uses py-motmetrics with a simplified protocol that does not ignore detections matched to distractor annotations, so the numbers are not comparable to official MOT17 benchmark results.

## Tracking comparison at inference size 640

| Sequence | Tracker | IDF1 | MOTA | ID switches | Misses | False positives | Recall |
|---|---|---|---|---|---|---|---|
| 05 | ByteTrack | 56.8 | 46.9 | 87 | 2790 | 794 | 59.7 |
| 05 | BoT-SORT | 60.7 | 49.4 | 62 | 2601 | 835 | 62.4 |
| 09 | ByteTrack | 52.1 | 45.5 | 55 | 1748 | 1101 | 67.2 |
| 09 | BoT-SORT | 48.3 | 46.8 | 53 | 1689 | 1092 | 68.3 |
| 10 | ByteTrack | 36.6 | 31.8 | 96 | 7755 | 905 | 39.6 |
| 10 | BoT-SORT | 41.0 | 34.0 | 48 | 7443 | 989 | 42.0 |

Findings:
- BoT-SORT produced 31% fewer ID switches in total (163 against 238) and higher MOTA on all three sequences. Its IDF1 advantage appears on sequences 05 and 10 and not on 09.
- Missed detections account for roughly 60 to 89% of all errors on every sequence. ID switches account for 1 to 2%. At this setting, detector recall is the main limit.

## Effect of image size and model size

The HD sequences (09 and 10) were rerun at inference size 1280 instead of 640. Sequence 05 is 640 by 480, so it was not rerun.

| Sequence | Tracker | Image size | IDF1 | MOTA | ID switches | Recall |
|---|---|---|---|---|---|---|
| 09 | ByteTrack | 640 | 52.1 | 45.5 | 55 | 67.2 |
| 09 | ByteTrack | 1280 | 51.5 | 41.9 | 43 | 71.3 |
| 09 | BoT-SORT | 640 | 48.3 | 46.8 | 53 | 68.3 |
| 09 | BoT-SORT | 1280 | 48.2 | 43.0 | 45 | 72.0 |
| 10 | ByteTrack | 640 | 36.6 | 31.8 | 96 | 39.6 |
| 10 | ByteTrack | 1280 | 44.1 | 43.0 | 174 | 55.6 |
| 10 | BoT-SORT | 640 | 41.0 | 34.0 | 48 | 42.0 |
| 10 | BoT-SORT | 1280 | 51.8 | 46.9 | 76 | 60.4 |

On sequence 05 only, replacing YOLOv8n with YOLOv8m (BoT-SORT) raised recall from 62.4 to 66.5 and IDF1 from 60.7 to 63.6. It also added 277 false positives, so MOTA stayed at about 49.5.

Findings:
- Higher resolution helped most on sequence 10, where recall rose by 16 to 18 points. It did little on sequence 09, where false positives increased and MOTA fell.
- Better recall came with more ID switches, especially for ByteTrack on sequence 10 (96 to 174).
- BoT-SORT outperformed ByteTrack on the two moving camera sequences (05 and 10) and was about equal on the static one (09), at both image sizes. This is consistent with the camera motion compensation in BoT-SORT, but each result is a single run on three sequences, so it is suggestive, not conclusive.

## Run it

    python src/detect_track.py --seq <path to a MOT17 sequence> --tracker botsort --imgsz 1280
    python eval/tracking_metrics.py --gt-root <path to MOT17 train> --pred-dir outputs/botsort

## Licences

MOT17 is licensed for non-commercial research use. Ultralytics YOLO is licensed under AGPL-3.0.