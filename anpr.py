"""
Optional ANPR add-on: read number plates of tracked vehicles.

Separate from main.py (which is untouched). Writes to outputs_anpr/.

Pipeline
  1. YOLOv8m + ByteTrack  -> vehicles with persistent IDs
  2. EasyOCR text detector/reader on the lower part of each vehicle box
  3. Plate-format rules (Indian style: AP10AR0658) pick out which text is a plate
     and fix position-dependent OCR mix-ups (O/0, I/1, ...)
  4. Per-vehicle voting across frames -> one plate string per track ID

Usage:  python anpr.py videos_anpr/anpr_source.mp4 [--every 2] [--max-frames N]
"""
import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import easyocr
import pandas as pd
from ultralytics import YOLO

OUT = Path("outputs_anpr")
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MIN_VEHICLE_W = 150  # px; smaller vehicles are too far away to read
PLATE_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$")  # e.g. AP10AR0658, TS09EG6531
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}


def fix_plate(text):
    """Return a valid plate string or None. Position-aware O/0-type correction."""
    t = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not 8 <= len(t) <= 10:
        return None
    # layout: 2 letters | 1-2 digits | 1-3 letters | 4 digits
    for n_mid in (2, 1):
        for n_let in (2, 1, 3):
            if 2 + n_mid + n_let + 4 != len(t):
                continue
            parts = [t[:2], t[2:2 + n_mid], t[2 + n_mid:2 + n_mid + n_let], t[-4:]]
            f = [
                "".join(TO_LETTER.get(c, c) for c in parts[0]),
                "".join(TO_DIGIT.get(c, c) for c in parts[1]),
                "".join(TO_LETTER.get(c, c) for c in parts[2]),
                "".join(TO_DIGIT.get(c, c) for c in parts[3]),
            ]
            cand = "".join(f)
            if PLATE_RE.match(cand):
                return cand
    return None


def strip_cyan_overlay(img):
    """The demo clip has the uploader's own cyan boxes and plate text burned in.
    Paint those pixels out so we read the real plate, not their overlay."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.dilate(cv2.inRange(hsv, (80, 90, 140), (100, 255, 255)), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=int, default=2, help="run OCR every N frames per vehicle")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--strip-cyan", action="store_true", help="remove burned-in cyan overlay before OCR")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    name = a.name or Path(a.video).stem
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.max_frames:
        total = min(total, a.max_frames)
    cap.release()

    model = YOLO("yolov8m.pt")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    writer = cv2.VideoWriter(str(OUT / f"{name}_anpr.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    votes = defaultdict(lambda: defaultdict(float))  # id -> plate -> summed conf
    reads = defaultdict(int)
    cls_of = {}
    best = {}  # id -> (area, crop) for the contact sheet
    t0 = time.time()
    n = 0
    stream = model.track(a.video, stream=True, persist=True, classes=VEHICLE_CLASSES, conf=0.3,
                         imgsz=1280, tracker="outputs/bytetrack_custom.yaml", verbose=False)
    for fi, r in enumerate(stream):
        if a.max_frames and fi >= a.max_frames:
            break
        clean = r.orig_img            # OCR reads this untouched frame
        frame = clean.copy()          # labels are drawn on this copy only
        if r.boxes.id is not None:
            for b, tid, c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.id.int().tolist(),
                                 r.boxes.cls.int().tolist()):
                x1, y1, x2, y2 = b
                cls_of[tid] = NAMES.get(c, "vehicle")
                if x2 - x1 >= MIN_VEHICLE_W and fi % a.every == 0:
                    h = y2 - y1
                    crop = clean[y1 + int(h * 0.35):y2, max(x1, 0):x2]  # plates are in the lower part
                    if crop.size and a.strip_cyan:
                        crop = strip_cyan_overlay(crop)
                    if crop.size:
                        sc = min(1.0, 640 / crop.shape[1])
                        small = cv2.resize(crop, None, fx=sc, fy=sc) if sc < 1 else crop
                        for box, txt, conf in reader.readtext(small, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "):
                            plate = fix_plate(txt)
                            if plate and conf > 0.2:
                                votes[tid][plate] += conf
                                reads[tid] += 1
                                pts = (box[0][0] / sc, box[0][1] / sc, box[2][0] / sc, box[2][1] / sc)
                                px1, py1 = max(x1, 0) + int(pts[0]), y1 + int(h * 0.35) + int(pts[1])
                                px2, py2 = max(x1, 0) + int(pts[2]), y1 + int(h * 0.35) + int(pts[3])
                                area = (px2 - px1) * (py2 - py1)
                                if area > best.get(tid, (0,))[0]:
                                    best[tid] = (area, clean[max(py1 - 6, 0):py2 + 6, max(px1 - 6, 0):px2 + 6].copy(), plate)
                cur = max(votes[tid], key=votes[tid].get) if votes[tid] else ""
                col = (0, 200, 0) if cur else (200, 200, 200)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                label = f"ID{tid} {cls_of[tid]} {cur}".strip()
                cv2.rectangle(frame, (x1, y1 - 28), (x1 + 11 * len(label) + 8, y1), col, -1)
                cv2.putText(frame, label, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        writer.write(frame)
        n += 1
        if n % 20 == 0:
            print(f"{n}/{total} frames, {time.time() - t0:.0f}s", flush=True)
    writer.release()
    secs = time.time() - t0

    rows = []
    for tid in sorted(cls_of):
        if votes[tid]:
            plate = max(votes[tid], key=votes[tid].get)
            conf = votes[tid][plate] / sum(votes[tid].values())
            rows.append(dict(vehicle_id=tid, type=cls_of[tid], plate=plate, n_reads=reads[tid],
                             vote_share=round(conf, 2), all_candidates=";".join(f"{p}:{v:.2f}" for p, v in votes[tid].items())))
        else:
            rows.append(dict(vehicle_id=tid, type=cls_of[tid], plate="", n_reads=0, vote_share=0, all_candidates=""))
    pd.DataFrame(rows).to_csv(OUT / f"{name}_plates.csv", index=False)
    crops_dir = OUT / f"{name}_crops"
    crops_dir.mkdir(exist_ok=True)
    for tid, (_, crop, _) in best.items():
        cv2.imwrite(str(crops_dir / f"id{tid}.jpg"), crop)
    (OUT / f"{name}_perf.txt").write_text(f"frames {n}\nseconds {secs:.1f}\nfps {n / secs:.2f}\n")
    print(f"done: {n} frames in {secs:.0f}s ({n / secs:.2f} FPS); {sum(1 for r in rows if r['plate'])}/{len(rows)} vehicles with a plate")


if __name__ == "__main__":
    main()
