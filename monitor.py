"""
Construction site safety monitor: combines the PPE model and the equipment model.

Three-stage pipeline:
  1. Dual detectors: the PPE model (workers + PPE) and the equipment model run on every frame.
  2. Tracking + proximity: ByteTrack gives each worker and machine a persistent track ID;
     for each worker we estimate the distance in metres from their feet to the nearest
     equipment (equipment model + the PPE model's "forklift"). Overlap counts as 0 m.
  3. Graded risk: a rule-based engine combines the proximity zone with helmet compliance
     into LOW / MEDIUM / HIGH. In videos the level is smoothed over the last 5 frames
     using the track ID, so a single wrong detection does not trigger an alert.

Risk rules (required PPE = helmet by default):
                     helmet ok   helmet not seen   helmet missing
  far   (>= 6 m)       LOW           LOW              MEDIUM
  near  (3 - 6 m)      MEDIUM        MEDIUM           HIGH
  danger (< 3 m)       HIGH          HIGH             HIGH

Distance is estimated from a single camera, using the worker's box height as a scale
(an average person is ~1.7 m tall). It is an approximation, not a calibrated measurement.

Usage (from the project folder, with .venv active):
    python monitor.py --source datasets/construction-ppe/images/val      # folder of images
    python monitor.py --source site_video.mp4                             # video
    python monitor.py --source 0                                          # webcam
Results: runs/monitor/<name>/ (annotated images or video + log.csv)
"""

import argparse
import csv
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
PERSON_HEIGHT_M = 1.7          # used to turn pixels into approximate metres
DANGER_M = 3.0                 # closer than this to equipment -> "danger" zone
WARNING_M = 6.0                # closer than this -> "near" zone
SMOOTH_FRAMES = 5              # video: risk level smoothed over this many frames per track

# PPE item -> (positive class, negative class) as named in the PPE model
PPE_ITEMS = {
    "helmet": ("helmet", "no_helmet"),
    "vest": ("vest", "no_vest"),
    "gloves": ("gloves", "no_gloves"),
    "boots": ("boots", "no_boots"),
    "goggles": ("goggles", "no_goggle"),
}
PERSON_CLASS = "person"
PPE_MODEL_EQUIPMENT = {"forklift"}   # PPE-model classes that also count as equipment

RISK_LEVELS = ["LOW", "MEDIUM", "HIGH"]
COLORS = {"LOW": (60, 180, 75), "MEDIUM": (0, 165, 255), "HIGH": (0, 0, 230)}
EQUIP_COLOR = (200, 120, 0)


# ---------------------------------------------------------------- data types
@dataclass
class Box:
    cls: str
    conf: float
    xyxy: tuple  # (x1, y1, x2, y2) in pixels
    track_id: int | None = None

    @property
    def area(self):
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def height(self):
        return max(1.0, self.xyxy[3] - self.xyxy[1])

    @property
    def feet(self):
        x1, _, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, y2)


@dataclass
class Worker:
    box: Box
    ppe: dict = field(default_factory=dict)       # item -> "ok" / "missing" / "not seen"
    nearest: Box | None = None
    distance_m: float | None = None
    ppe_status: str = "OK"                        # OK / VIOLATION / UNKNOWN
    zone: str = "far"                             # far / near / danger (proximity)
    risk_raw: str = "LOW"                         # this frame only
    risk: str = "LOW"                             # after smoothing over the track


# ---------------------------------------------------------------- geometry
def overlap_fraction(inner, outer):
    """Fraction of box `inner` that lies inside box `outer`."""
    ix1, iy1 = max(inner.xyxy[0], outer.xyxy[0]), max(inner.xyxy[1], outer.xyxy[1])
    ix2, iy2 = min(inner.xyxy[2], outer.xyxy[2]), min(inner.xyxy[3], outer.xyxy[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / inner.area if inner.area > 0 else 0.0


def point_to_box_px(pt, box):
    """Pixel distance from a point to the nearest edge of a box (0 if inside)."""
    x, y = pt
    x1, y1, x2, y2 = box.xyxy
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return float(np.hypot(dx, dy))


def estimate_distance_m(worker, equip):
    """Approximate metres from the worker's feet to the equipment box.
    Scale = 1.7 m / worker box height in pixels."""
    if overlap_fraction(worker, equip) > 0.3:   # worker drawn mostly on the machine
        return 0.0
    px = point_to_box_px(worker.feet, equip)
    return px * PERSON_HEIGHT_M / worker.height


# ---------------------------------------------------------------- core logic
def risk_level(zone, ppe_status):
    """Rule table from the module docstring."""
    if zone == "danger":
        return "HIGH"
    if zone == "near":
        return "HIGH" if ppe_status == "VIOLATION" else "MEDIUM"
    return "MEDIUM" if ppe_status == "VIOLATION" else "LOW"


class RiskSmoother:
    """Per track ID, report the most severe level seen in at least 2 of the last N frames.
    One-frame spikes (a missed helmet, a flickering box) are ignored."""

    def __init__(self, n=SMOOTH_FRAMES):
        self.n, self.hist = n, {}

    def update(self, track_id, level):
        if track_id is None:
            return level
        h = self.hist.setdefault(track_id, [])
        h.append(level)
        del h[:-self.n]
        if len(h) < 2:
            return level
        for lvl in reversed(RISK_LEVELS):           # HIGH, MEDIUM, LOW
            if h.count(lvl) >= 2:
                return lvl
        return min(h, key=RISK_LEVELS.index)     # nothing repeated yet: least severe


def analyse(ppe_boxes, equip_boxes, required=("helmet",)):
    """Turn raw detections from both models into a list of Workers with statuses."""
    persons = [b for b in ppe_boxes if b.cls.lower() == PERSON_CLASS]
    gear = [b for b in ppe_boxes if b.cls.lower() not in {PERSON_CLASS} | PPE_MODEL_EQUIPMENT]
    equipment = list(equip_boxes) + [b for b in ppe_boxes if b.cls.lower() in PPE_MODEL_EQUIPMENT]

    # A person inside the upper part of a machine's box is its operator (in the cab), not a
    # worker on foot: their feet don't reach the machine's ground contact area.
    def is_operator(p):
        for e in equipment:
            if overlap_fraction(p, e) >= 0.6:
                ey1, ey2 = e.xyxy[1], e.xyxy[3]
                if p.xyxy[3] < ey1 + 0.75 * (ey2 - ey1) and p.height < 0.5 * (ey2 - ey1):
                    return True
        return False

    operators = [p for p in persons if is_operator(p)]
    workers = [Worker(box=p) for p in persons if not any(p is o for o in operators)]

    # 1. assign each PPE detection to the worker that contains most of it
    assigned = {i: [] for i in range(len(workers))}
    for g in gear:
        scores = [overlap_fraction(g, w.box) for w in workers]
        if scores and max(scores) >= 0.5:
            assigned[int(np.argmax(scores))].append(g)

    for i, w in enumerate(workers):
        found = {g.cls.lower() for g in assigned[i]}
        for item, (pos, neg) in PPE_ITEMS.items():
            if neg.lower() in found:
                w.ppe[item] = "missing"          # model explicitly saw the violation
            elif pos.lower() in found:
                w.ppe[item] = "ok"
            else:
                w.ppe[item] = "not seen"         # e.g. feet hidden, too small
        req = [w.ppe[r] for r in required]
        if "missing" in req:
            w.ppe_status = "VIOLATION"
        elif "not seen" in req:
            w.ppe_status = "UNKNOWN"
        else:
            w.ppe_status = "OK"

        # 2. proximity to the nearest equipment
        if equipment:
            dists = [estimate_distance_m(w.box, e) for e in equipment]
            j = int(np.argmin(dists))
            w.nearest, w.distance_m = equipment[j], dists[j]
            w.zone = "danger" if dists[j] < DANGER_M else "near" if dists[j] < WARNING_M else "far"

        # 3. graded risk for this frame (smoothing happens in main, per track ID)
        w.risk_raw = w.risk = risk_level(w.zone, w.ppe_status)
    return workers, equipment, operators


# ---------------------------------------------------------------- drawing
def _label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw(img, workers, equipment, operators=()):
    out = img.copy()
    for o in operators:
        x1, y1, x2, y2 = map(int, o.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (180, 180, 180), 2)
        _label(out, "operator", x1, y1, (120, 120, 120))
    for e in equipment:
        x1, y1, x2, y2 = map(int, e.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), EQUIP_COLOR, 2)
        tid = f"#{e.track_id} " if e.track_id is not None else ""
        _label(out, f"{tid}{e.cls} {e.conf:.2f}", x1, y1, EQUIP_COLOR)
    for k, w in enumerate(workers):
        color = COLORS[w.risk]
        x1, y1, x2, y2 = map(int, w.box.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        missing = [i for i, s in w.ppe.items() if s == "missing"]
        wid = w.box.track_id if w.box.track_id is not None else k
        txt = f"ID{wid} {w.risk}"
        if missing:
            txt += " no " + "/".join(missing)
        if w.distance_m is not None:
            txt += f" {w.distance_m:.1f}m"
        _label(out, txt, x1, y1, color)
        if w.nearest is not None and w.zone != "far":
            ex1, ey1, ex2, ey2 = w.nearest.xyxy
            fx, fy = w.box.feet
            nx, ny = min(max(fx, ex1), ex2), min(max(fy, ey1), ey2)
            cv2.line(out, (int(fx), int(fy)), (int(nx), int(ny)), color, 2)
    n = {s: sum(w.risk == s for w in workers) for s in RISK_LEVELS}
    _label(out, f"Workers {len(workers)} | LOW {n['LOW']}  MEDIUM {n['MEDIUM']}  HIGH {n['HIGH']}",
           5, 22, (40, 40, 40))
    return out


# ---------------------------------------------------------------- running the models
def to_boxes(result, conf):
    names = result.names
    ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
    boxes = []
    for xyxy, c, k, tid in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.cls.tolist(), ids):
        if c >= conf:
            boxes.append(Box(names[int(k)], float(c), tuple(xyxy), tid))
    return boxes


def first_existing(*paths):
    for p in paths:
        if Path(p).exists():
            return str(p)
    raise FileNotFoundError(f"None of these weights exist: {paths}")


def main():
    global DANGER_M, WARNING_M
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="image, folder, video file, or 0 for webcam")
    ap.add_argument("--ppe", default=None, help="PPE weights (default: weights/ppe_best.pt)")
    ap.add_argument("--equipment", default=None, help="equipment weights (default: weights/equipment_best.pt)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--required", default="helmet", help="PPE items every worker must wear, e.g. helmet,vest")
    ap.add_argument("--danger", type=float, default=DANGER_M, help="'danger' zone distance in metres")
    ap.add_argument("--warning", type=float, default=WARNING_M, help="'near' zone distance in metres")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    ap.add_argument("--name", default="run", help="output folder name under runs/monitor/")
    ap.add_argument("--show", action="store_true", help="show a live window (press q to quit)")
    args = ap.parse_args()

    DANGER_M, WARNING_M = args.danger, args.warning
    required = tuple(s.strip() for s in args.required.split(",") if s.strip())

    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    ppe_w = args.ppe or first_existing("weights/ppe_best.pt", "runs/ppe_sovanda/weights/best.pt")
    eq_w = args.equipment or first_existing("weights/equipment_best.pt", "runs/equipment_sovanda/weights/best.pt")
    print(f"Device: {device}\nPPE model: {ppe_w}\nEquipment model: {eq_w}")
    ppe_model, eq_model = YOLO(ppe_w), YOLO(eq_w)

    out_dir = Path("runs/monitor") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["source", "frame", "track_id", "risk", "risk_this_frame", "ppe_status", "zone",
                     "distance_m", "nearest_equipment", "nearest_equipment_id", *PPE_ITEMS.keys()])

    source = 0 if args.source == "0" else args.source
    is_video = source == 0 or Path(str(source)).suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    video_out = None
    counts = {lvl: 0 for lvl in RISK_LEVELS}
    smoother = RiskSmoother()
    n_frames, t_start = 0, None
    n_operator_frames = 0

    # Stage 1 + 2: both detectors run on every frame; ByteTrack keeps IDs across frames
    # (for a folder of unrelated images tracking just gives each box an ID)
    track_kw = dict(conf=args.conf, device=device, verbose=False, persist=True, tracker=args.tracker)
    ppe_stream = ppe_model.track(source, stream=True, **track_kw)
    for frame_i, ppe_res in enumerate(ppe_stream):
        if t_start is None:
            t_start = time.perf_counter()     # start after the first frame (model warm-up)
        else:
            n_frames += 1
        img = ppe_res.orig_img
        eq_res = eq_model.track(img, **track_kw)[0]
        workers, equipment, operators = analyse(to_boxes(ppe_res, args.conf), to_boxes(eq_res, args.conf), required)
        n_operator_frames += len(operators)

        # Stage 3: smooth the risk level per worker track (videos only)
        for w in workers:
            if is_video:
                w.risk = smoother.update(w.box.track_id, w.risk_raw)
        annotated = draw(img, workers, equipment, operators)

        src_name = Path(ppe_res.path).name
        for k, w in enumerate(workers):
            counts[w.risk] += 1
            writer.writerow([src_name, frame_i, w.box.track_id if w.box.track_id is not None else k,
                             w.risk, w.risk_raw, w.ppe_status, w.zone,
                             None if w.distance_m is None else round(w.distance_m, 2),
                             w.nearest.cls if w.nearest else "",
                             w.nearest.track_id if w.nearest else "", *w.ppe.values()])

        if is_video:
            if video_out is None:
                h, wd = annotated.shape[:2]
                src_fps = cv2.VideoCapture(source).get(cv2.CAP_PROP_FPS) if source != 0 else 0
                src_fps = src_fps if src_fps and src_fps > 0 else 20   # keep the original playback speed
                video_out = cv2.VideoWriter(str(out_dir / "monitor.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (wd, h))
            video_out.write(annotated)
        else:
            cv2.imwrite(str(out_dir / src_name), annotated)

        if args.show:
            cv2.imshow("Construction monitor", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if video_out is not None:
        video_out.release()
    log.close()
    cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start if t_start else 0
    fps = n_frames / elapsed if elapsed > 0 else 0.0
    summary = (f"Frames: {n_frames + (1 if t_start else 0)} | Pipeline speed: {fps:.1f} FPS on {device} "
               f"(both detectors + tracking + risk scoring + drawing)\n"
               f"Worker risk levels (worker-frames): {counts}\n"
               f"Machine operators detected in cabs (ignored, operator-frames): {n_operator_frames}\n")
    (out_dir / "summary.txt").write_text(summary)
    print(summary + f"Saved to {out_dir}/ (annotated output, log.csv, summary.txt)")


if __name__ == "__main__":
    main()
