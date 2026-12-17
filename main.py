"""
Vehicle tracking and speed estimation from CCTV video.

Pipeline:  YOLO detection -> ByteTrack IDs -> virtual line crossings -> speed (km/h)

Usage:
    python main.py                 # process all three videos
    python main.py video_2         # process one video
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ----------------------------------------------------------------------------
# CONFIGURATION  (edit this block to change calibration)
# ----------------------------------------------------------------------------
# For every video we define 3 horizontal virtual lines (y pixel, in the original
# video resolution) and the real-world distance in metres between consecutive
# lines. Speed = distance / time between crossings.
#
# IMPORTANT: the distances are ESTIMATES, derived from the lane-marking
# pattern visible in each video (no surveyed ground truth was provided).
# They set the scale of every speed value, so speeds are approximate.
VIDEO_CONFIG = {
    "video_1": {"lines_y": [600, 760, 920], "distances_m": [12.0, 12.0]},   # highway, tilt-shift footage
    "video_2": {"lines_y": [450, 600, 750], "distances_m": [12.0, 12.0]},   # city road, ~9 m dash cycle
    "video_3": {"lines_y": [330, 450, 570], "distances_m": [18.0, 18.0]},   # motorway, ~18 m dash cycle
}

MODEL_NAME = "yolov8m.pt"           # pretrained COCO model
CONF = 0.3                          # detection confidence
IMGSZ = 960                         # inference size
# COCO class ids that are vehicles. COCO has no auto-rickshaw class, so those
# are usually detected as car / motorcycle / truck.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

MIN_SPEED_KMH = 5                   # slower than this is treated as unreliable
MAX_SPEED_KMH = 200                 # faster than this is treated as unreliable
MIN_TRACK_FRAMES = 5                # ignore tracks shorter than this (flicker)
SMOOTH_ALPHA = 0.5                  # EMA factor for the reference-point y position

VIDEO_DIR = Path("videos")
OUT_DIR = Path("outputs")


def write_tracker_config():
    """ByteTrack settings. track_buffer is in frames; 60 keeps IDs alive through
    short detection gaps / dropped frames."""
    path = OUT_DIR / "bytetrack_custom.yaml"
    path.write_text(
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.4\n"
        "track_low_thresh: 0.1\n"
        "new_track_thresh: 0.5\n"
        "track_buffer: 60\n"
        "match_thresh: 0.8\n"
        "fuse_score: True\n"
    )
    return str(path)


def process_video(name, model, tracker_cfg):
    cfg = VIDEO_CONFIG[name]
    lines_y = cfg["lines_y"]
    distances = cfg["distances_m"]

    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4"))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None          # created after we know the nominal fps (first few frames)
    prev_ts = None
    dts = []

    # Per-vehicle data, keyed by track id
    info = {}      # id -> dict(first_t, last_t, frames, class_votes, smooth_y, prev_y, prev_t)
    crossings = {}  # id -> {line_index: crossing_time_seconds}
    speeds = {}     # id -> list of segment speeds (km/h)
    shown_speed = {}  # id -> speed text currently displayed

    frame_idx = 0
    n_gaps = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Real timestamp of this frame (seconds). Using timestamps instead of
        # frame_index / fps makes speed correct when frames are missing.
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if prev_ts is not None:
            dts.append(t - prev_ts)
        prev_ts = t

        result = model.track(frame, persist=True, tracker=tracker_cfg, conf=CONF,
                             imgsz=IMGSZ, classes=list(VEHICLE_CLASSES), verbose=False)[0]

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().numpy()
            classes = boxes.cls.int().cpu().numpy()
            for (x1, y1, x2, y2), tid, cls in zip(xyxy, ids, classes):
                tid = int(tid)
                foot_x, foot_y = (x1 + x2) / 2, y2     # bottom-centre of the box
                v = info.get(tid)
                if v is None:
                    v = info[tid] = dict(first_t=t, last_t=t, frames=0, votes={},
                                         smooth_y=foot_y, prev_y=None, prev_t=None)
                v["frames"] += 1
                v["last_t"] = t
                v["votes"][int(cls)] = v["votes"].get(int(cls), 0) + 1

                # smooth the reference point so one noisy box doesn't trigger a crossing
                v["smooth_y"] = SMOOTH_ALPHA * foot_y + (1 - SMOOTH_ALPHA) * v["smooth_y"]
                y_now = v["smooth_y"]

                # check each virtual line for a crossing between the previous and current frame
                if v["prev_y"] is not None:
                    for li, ly in enumerate(lines_y):
                        a, b = v["prev_y"] - ly, y_now - ly
                        if a * b < 0 and li not in crossings.setdefault(tid, {}):
                            # linear interpolation gives the sub-frame crossing time
                            frac = abs(a) / (abs(a) + abs(b))
                            crossings[tid][li] = v["prev_t"] + frac * (t - v["prev_t"])
                            update_speeds(tid, crossings[tid], distances, speeds)
                v["prev_y"], v["prev_t"] = y_now, t

                # draw
                label_cls = VEHICLE_CLASSES[max(v["votes"], key=v["votes"].get)]
                if tid in speeds and speeds[tid]:
                    shown_speed[tid] = f"{np.mean(speeds[tid]):.0f} km/h"
                text = f"ID{tid} {label_cls}" + (f" {shown_speed[tid]}" if tid in shown_speed else "")
                color = (0, 200, 0) if tid in shown_speed else (0, 165, 255)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (int(x1), int(y1) - th - 8), (int(x1) + tw + 4, int(y1)), color, -1)
                cv2.putText(frame, text, (int(x1) + 2, int(y1) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.circle(frame, (int(foot_x), int(foot_y)), 4, (0, 0, 255), -1)

        # measurement lines + header
        for li, ly in enumerate(lines_y):
            cv2.line(frame, (0, ly), (width, ly), (255, 255, 0), 2)
            cv2.putText(frame, f"L{li + 1}", (10, ly - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"{name}  t={t:6.2f}s  line gaps: {distances} m (approx. calibration)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # open the writer once we have a few frame intervals to estimate nominal fps
        if writer is None and len(dts) >= 20:
            fps = 1.0 / float(np.median(dts))
            writer = cv2.VideoWriter(str(OUT_DIR / f"{name}_annotated.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for buffered in pending:
                writer.write(buffered)
            pending.clear()
        if writer is None:
            pending.append(frame.copy())
        else:
            writer.write(frame)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  {name}: {frame_idx}/{total} frames", flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    # ---- per-vehicle summary ----
    rows = []
    for tid, v in sorted(info.items()):
        if v["frames"] < MIN_TRACK_FRAMES:
            continue
        seg = [s for s in speeds.get(tid, []) if MIN_SPEED_KMH <= s <= MAX_SPEED_KMH]
        cr = crossings.get(tid, {})
        if seg:
            # overall speed = total distance / total time between first and last crossing
            idxs = sorted(cr)
            total_d = sum(distances[i] for i in range(idxs[0], idxs[-1]))
            overall = total_d / abs(cr[idxs[-1]] - cr[idxs[0]]) * 3.6
            speed, max_speed, note = round(overall, 1), round(max(seg), 1), "ok"
            # lower lines (larger y) are nearer the camera in these views
            direction = "towards camera" if cr[idxs[0]] < cr[idxs[-1]] else "away from camera"
        else:
            speed, max_speed, direction = "NA", "NA", ""
            note = "crossed <2 lines" if len(cr) < 2 else "speed outside plausible range"
        rows.append(dict(
            vehicle_id=tid,
            vehicle_type=VEHICLE_CLASSES[max(v["votes"], key=v["votes"].get)],
            first_detected_s=round(v["first_t"], 2),
            last_detected_s=round(v["last_t"], 2),
            frames_tracked=v["frames"],
            direction=direction,
            estimated_speed_kmh=speed,
            max_speed_kmh=max_speed,
            note=note,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"{name}_summary.csv", index=False)

    n_speed = int((df["note"] == "ok").sum()) if len(df) else 0
    print(f"{name}: {frame_idx} frames, timestamp gaps >1.5x median: "
          f"{int((np.array(dts) > 1.5 * np.median(dts)).sum())}, "
          f"{len(df)} vehicles, {n_speed} with speed", flush=True)
    return df


pending = []   # frames buffered until the writer is created


def update_speeds(tid, cr, distances, speeds):
    """Recompute segment speeds for consecutive line pairs that both have crossing times."""
    segs = []
    for i in range(len(distances)):
        if i in cr and i + 1 in cr:
            dt = abs(cr[i + 1] - cr[i])
            if dt > 0:
                segs.append(distances[i] / dt * 3.6)   # m/s -> km/h
    speeds[tid] = segs


def main():
    OUT_DIR.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(VIDEO_CONFIG)
    tracker_cfg = write_tracker_config()
    for name in names:
        pending.clear()
        model = YOLO(MODEL_NAME)     # fresh model per video so tracker state is reset
        process_video(name, model, tracker_cfg)


if __name__ == "__main__":
    main()
