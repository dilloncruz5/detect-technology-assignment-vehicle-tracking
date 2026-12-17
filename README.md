# Vehicle Tracking & Speed Estimation from CCTV Video

Give it a fixed-camera traffic video and it will spot the vehicles, follow each one with its own ID, and work out
roughly how fast it was going in km/h. You get an annotated video and a CSV summary for every clip.
It was built as an assignment for Detect Technologies, and it's meant to be small and easy to explain.

![Highway, tracked](docs/video_1.jpg)
![Motorway, tracked](docs/video_3.jpg)

## What it does
1. **Detects** cars, motorcycles, buses and trucks with a pretrained YOLOv8 model.
2. **Tracks** them with ByteTrack so a vehicle keeps the same ID while it's in view.
3. **Measures speed** using three virtual lines drawn across the road. When a vehicle's bottom-centre point crosses a
   line we record the time; speed = distance between lines / time between crossings.
4. **Writes** `outputs/video_N_summary.csv` (type, first/last seen, frames tracked, direction, speed, max speed).
   Vehicles that never cross two lines get `NA` instead of a made-up number.

### The tricky bit: dropped frames
The three test videos don't share a frame rate (30 fps, 10 fps, and one that's nominally 25 fps but has 373 timestamp gaps
of up to 3 seconds). So we never use `frame / fps`; we read each frame's real timestamp and interpolate the exact moment of
each line crossing. That keeps speeds sensible even when frames go missing.

## Results (full videos, actual runs)
| Video | Vehicles tracked | With a speed | Median speed |
|---|---|---|---|
| video_1 (30 fps highway) | 306 | 97 | 62 km/h |
| video_2 (10 fps city road) | 83 | 24 | 60 km/h |
| video_3 (~25 fps, 373 gaps) | 331 | 254 | 54 km/h |

## Please read: the speeds are approximate
Pixels can't become km/h without real-world scale, and we had no surveyed distances. The gap between the lines
(`VIDEO_CONFIG` at the top of `main.py`) is **our estimate from lane-marking patterns** (12 m / 12 m for videos 1-2,
18 m / 18 m for video 3). Speeds scale directly with those numbers and haven't been checked against ground truth.
To calibrate properly, measure a real distance on the road and edit `lines_y` / `distances_m`.

## Bonus: accident detection (`accident.py`)
Video 2 contains a motorcycle crash. A separate script watches for a box lying flat for its class, sudden stops, sudden
speed bursts, and neighbours swerving. When the score passes a threshold the output flickers red with an
"ACCIDENT DETECTED" banner.

![Accident flagged](docs/accident.jpg)

On video 2 it first fires at 15.1 s on the fallen bike and nowhere else in that clip. We tuned it on that one clip and
haven't tested it on the other two videos, so expect false alarms elsewhere.

## Optional: number plate reading (`anpr.py`)

A separate script (`main.py` is untouched). It tracks vehicles, reads plates with EasyOCR, and votes across frames so
each vehicle ID gets one plate. Plate-format rules (Indian style, e.g. `AP10AR0658`) decide which text counts as a plate
and fix position-based mix-ups such as `O` vs `0`. Output goes to `outputs_anpr/`.

**None of the three company videos can be used for this.** Plates there are tiny or not facing the camera. A 150-frame
run on video 1 found 0 plates across 40 tracked vehicles. So I tested on a different clip: SmartCow's "ANPR India
Detection Demo" (CC BY, see `videos_anpr/ATTRIBUTION.txt`), 22 s of close-up traffic.

![ANPR](docs/anpr.jpg)

Annotated video: [anpr-v1 release](https://github.com/dilloncruz5/detect-technology-assignment-vehicle-tracking/releases/tag/anpr-v1). That clip already has the uploader's cyan boxes and plate text drawn
on it, so you'll see two sets of annotations. My script paints that cyan out before OCR so it can't read their text
instead of the real plate.

| | |
|---|---|
| Vehicles tracked | 44 |
| Vehicles given a plate | 10 |
| Plates I could check by eye | 9 |
| Exactly right | **6 of 9 (67%)** |
| Average character similarity on those 9 | 0.92 |
| Speed | 1.4 FPS, CPU only (OCR is the slow part) |

The three wrong ones are one character off (`TS09PI1619` vs `TS09PA1619`), two characters off (`GI3EB1617` vs
`TS13EB1617`), and mostly wrong (`PO98O3996` vs `AP09BG3996`). One more read (`AP09CP3546`) couldn't be checked because the
plate is partly hidden. Only 10 of 44 vehicles got a read at all, mainly because motorcycles, distant vehicles and
partly hidden plates are skipped or unreadable. Of the 12 large non-motorcycle vehicles I inspected with no read, about
two had a plate you could read by eye (small, at an angle).

How honest is this number? The "right answer" for each plate is me reading the saved crops in
`outputs_anpr/crops/`, not an independent labeller, and it's 9 plates from one clip. Treat it as "works on clear,
front-on plates, struggles otherwise", not as a benchmark. Details are in `outputs_anpr/anpr_evaluation.csv`.

A bug I caught along the way: my first run read text from frames that already had my own labels drawn on them, so two
vehicles "got" another car's plate. Fixed by always reading from the untouched frame; the numbers above are from the fixed
version.

```bash
pip install -r requirements-anpr.txt
python anpr.py videos_anpr/anpr_source.mp4 --strip-cyan --name anpr_demo
```

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put video_1.mp4, video_2.mp4, video_3.mp4 in videos/  (not included)
python main.py              # all videos, or: python main.py video_2
python accident.py video_2  # accident detection
```
Weights download automatically. Expect roughly 2-4 frames/s on a laptop, so about 25 minutes for all three.

## Known limitations
- Lines are horizontal, and perspective means a fixed pixel gap isn't a fixed metre gap across the lane.
- Per-segment ("max") speeds are noisy, especially at 10 fps.
- Blurry or dense footage fragments IDs, and parked vehicles get no speed.
- COCO has no auto-rickshaw class, so those show up as car, motorcycle or truck.
- The input videos and the problem statement are not in this repo (not ours to redistribute). Summaries and screenshots are in `outputs/` and `docs/`.
- The annotated output videos are in the [v1.0 release](https://github.com/dilloncruz5/detect-technology-assignment-vehicle-tracking/releases/tag/v1.0) (too large for the repo itself). They show our own annotations drawn on the company's footage.

Licence: MIT for the code. The demo clip in `videos_anpr/` is CC BY (SmartCow).
