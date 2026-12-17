"""
Accident detection add-on (separate from main.py, which is left untouched).

Idea: an accident shows up as an abrupt change in how a vehicle moves, and as
disorder in the vehicles around it. For every tracked vehicle we look at:
  1. sudden stop   - it was moving fast and its speed collapses within a fraction of a second
  2. shape change  - its box becomes much wider than tall (bike/car has fallen or spun)
  3. sudden burst  - a large jump in speed (acceleration) compared with its own recent motion
  4. swerving      - neighbours abruptly change direction near it
Scores are combined; when the score passes a threshold the frame is flagged and the
output video flickers with a red tint and shows an ACCIDENT banner.

Usage:  python accident.py [video_name]      (default video_2)
Output: outputs/<video>_accident.mp4 and outputs/<video>_accident_events.csv
"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

VIDEO_DIR, OUT_DIR, CACHE_DIR = Path("videos"), Path("outputs"), Path("accident_cache")
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def track_video(name):
    """Detect + track once and cache the boxes, so analysis can be tuned quickly."""
    cache = CACHE_DIR / f"{name}_tracks.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    CACHE_DIR.mkdir(exist_ok=True)
    cfg = str(OUT_DIR / "bytetrack_custom.yaml")      # same tracker settings as main.py
    model = YOLO("yolov8m.pt")
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4"))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        r = model.track(frame, persist=True, tracker=cfg, conf=0.3, imgsz=960,
                        classes=list(VEHICLE_CLASSES), verbose=False)[0]
        dets = []
        if r.boxes is not None and r.boxes.id is not None:
            for b, i, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy(),
                               r.boxes.cls.int().cpu().numpy()):
                dets.append((int(i), int(c), *[float(v) for v in b]))
        frames.append((t, dets))
    cap.release()
    pickle.dump(frames, open(cache, "wb"))
    return frames



# ---------------------------------------------------------------------------
# Accident rules (all thresholds in one place)
# ---------------------------------------------------------------------------
FALLEN_RATIO = {3: 1.7, 2: 2.3, 5: 3.0, 7: 3.0}  # box width/height that means "lying on its side"
FALLEN_FRAMES = 2            # shape must persist this many frames
STOP_BEFORE, STOP_AFTER = 1.0, 0.3   # body-heights per second: was moving fast -> almost stopped
BURST_JUMP = 4.0             # sudden change in speed (body-heights/s) within ~0.3 s
SWERVE_DEG = 70              # neighbour heading change counted as swerving
SWERVE_COUNT = 2             # neighbours swerving near the same vehicle
CUT_THRESHOLD = 40.0         # mean grey-level change between frames that counts as a scene cut
ALERT_HOLD_S = 3.0           # keep the alert on this long after the last trigger
MIN_SCORE = 2                # combined score needed to raise an alert


def box_features(frames):
    """Per-track time series: centre, height, aspect ratio, class, time."""
    tracks = {}
    for k, (t, dets) in enumerate(frames):
        for tid, cls, x1, y1, x2, y2 in dets:
            tracks.setdefault(tid, []).append((k, t, cls, (x1 + x2) / 2, (y1 + y2) / 2,
                                               max(y2 - y1, 1.0), (x2 - x1) / max(y2 - y1, 1.0)))
    return tracks


def analyse(frames, cuts):
    """Return {frame_index: (score, [reasons], vehicle_id)} for frames that trigger."""
    tracks = box_features(frames)
    # velocity per track per frame in body-heights/second (scale independent)
    vel = {}
    for tid, h in tracks.items():
        for j in range(2, len(h)):
            k, t, _, cx, cy, hh, _ = h[j]
            k0, t0, _, cx0, cy0, hh0, _ = h[j - 2]
            if t - t0 <= 0 or k - k0 > 4:
                continue
            vel[(tid, k)] = (((cx - cx0) / (t - t0)) / hh, ((cy - cy0) / (t - t0)) / hh)
    events = {}

    def add(k, tid, reason, pts):
        s, r, _ = events.get(k, (0, [], tid))
        events[k] = (s + pts, r + [reason], tid)

    for tid, h in tracks.items():
        fallen_run = 0
        for j in range(len(h)):
            k, t, cls, cx, cy, hh, ratio = h[j]
            if any(abs(k - c) <= 4 for c in cuts):
                fallen_run = 0
                continue
            # 1. shape change: box lying flat
            if ratio > FALLEN_RATIO[cls]:
                fallen_run += 1
                if fallen_run >= FALLEN_FRAMES:
                    add(k, tid, "fallen", 2)
            else:
                fallen_run = 0
            # 2/3. sudden stop and burst: compare motion before and after this frame
            before = [np.hypot(*vel[(tid, a[0])]) for a in h[max(0, j - 5):j] if (tid, a[0]) in vel]
            after = [np.hypot(*vel[(tid, a[0])]) for a in h[j:j + 3] if (tid, a[0]) in vel]
            if len(before) >= 3 and len(after) >= 2:
                b, a = np.mean(before), np.mean(after)
                if b > STOP_BEFORE and a < STOP_AFTER:
                    add(k, tid, "sudden_stop", 1)
                if abs(a - b) > BURST_JUMP:
                    add(k, tid, "burst", 1)
    # 4. swerving: several vehicles near each other change heading sharply at once
    for k, (t, dets) in enumerate(frames):
        if any(abs(k - c) <= 4 for c in cuts):
            continue
        sw = []
        for tid, *_ in dets:
            v1, v0 = vel.get((tid, k)), vel.get((tid, k - 3))
            if v1 is None or v0 is None or min(np.hypot(*v1), np.hypot(*v0)) < 0.5:
                continue
            ang = abs(np.degrees(np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])))
            if min(ang, 360 - ang) > SWERVE_DEG:
                sw.append(tid)
        if len(sw) >= SWERVE_COUNT:
            add(k, sw[0], "swerving", 1)
    return {k: v for k, v in events.items() if v[0] >= MIN_SCORE}


def find_cuts(name):
    """Frames where the whole picture changes (editing cuts) - motion rules are ignored there."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4"))
    prev, cuts, k = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(float)
        if prev is not None and np.abs(g - prev).mean() > CUT_THRESHOLD:
            cuts.append(k)
        prev, k = g, k + 1
    return cuts


def render(name, frames, events):
    """Write the video: normal boxes, red flicker + banner while an alert is active."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4"))
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = 1.0 / float(np.median(np.diff([t for t, _ in frames])))
    out = cv2.VideoWriter(str(OUT_DIR / f"{name}_accident.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    trig_times = sorted((frames[k][0], k) for k in events)
    alert_ids, k = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t, dets = frames[k]
        for tid, cls, x1, y1, x2, y2 in dets:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
            cv2.putText(frame, f"ID{tid} {VEHICLE_CLASSES[cls]}", (int(x1), int(y1) - 5), 0, 0.6, (0, 200, 0), 2)
        recent = [(tt, kk) for tt, kk in trig_times if 0 <= t - tt <= ALERT_HOLD_S]
        if recent:
            for tt, kk in recent:
                alert_ids[events[kk][2]] = t
            if int(t * 4) % 2 == 0:                     # flicker ~2 times per second
                red = np.zeros_like(frame); red[:] = (0, 0, 255)
                frame = cv2.addWeighted(frame, 0.65, red, 0.35, 0)
            cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 200), -1)
            cv2.putText(frame, "ACCIDENT DETECTED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
            for tid, cls, x1, y1, x2, y2 in dets:       # highlight the vehicles involved
                if tid in alert_ids and t - alert_ids[tid] <= 0.5:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 5)
        out.write(frame)
        k += 1
    cap.release(); out.release()


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "video_2"
    frames = track_video(name)
    cuts = find_cuts(name)
    events = analyse(frames, cuts)
    rows = [dict(frame=k, time_s=round(frames[k][0], 2), vehicle_id=v[2], score=v[0], reasons="+".join(v[1]))
            for k, v in sorted(events.items())]
    pd.DataFrame(rows).to_csv(OUT_DIR / f"{name}_accident_events.csv", index=False)
    print("scene cuts at frames:", cuts)
    print(len(rows), "alert frames; first/last:", rows[:1], rows[-1:])
    if "--no-render" not in sys.argv:
        render(name, frames, events)
