# Construction Site Monitoring (AIN 320)

Two YOLO object-detection models for construction sites:

| Model | Dataset | Notebook |
|---|---|---|
| PPE detection (12 classes: helmet, vest, gloves, boots, goggles, Person, no_* , forklift) | [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) | `ppe.ipynb` |
| Construction equipment detection (7 classes: bulldozer, dump truck, excavator, grader, loader, mobile crane, roller) | [heavy-equipmentv1iyolov11](https://platform.ultralytics.com/clive-rogers/datasets/heavy-equipmentv1iyolov11) (Ultralytics Platform) | `equipment.ipynb` |

## Combined safety monitor (`monitor.py`)

Three-stage pipeline:
1. **Dual detectors:** the PPE model (workers + PPE) and the equipment model run on every frame.
2. **Tracking + proximity:** ByteTrack assigns persistent track IDs to workers and machines; for each worker the distance from their feet to the nearest equipment is estimated in metres (worker height ≈ 1.7 m is used as the scale; overlap = 0 m). Equipment = equipment model + the PPE model's `forklift`.
3. **Graded risk:** a rule-based engine combines proximity and helmet compliance into LOW / MEDIUM / HIGH. In videos the level is smoothed per track ID (most severe level seen in ≥ 2 of the last 5 frames), so one wrong detection doesn't raise an alert.

| Proximity to equipment | Helmet worn | Helmet not visible | No helmet |
|---|---|---|---|
| Far (≥ 6 m) | LOW | LOW | MEDIUM |
| Near (3–6 m) | MEDIUM | MEDIUM | HIGH |
| Danger (< 3 m) | HIGH | HIGH | HIGH |

```bash
python monitor.py --source datasets/construction-ppe/images/val --name val     # folder of images
python monitor.py --source site_video.mp4 --name video                         # video
python monitor.py --source 0 --show                                            # webcam
python monitor.py --source img.jpg --required helmet,vest --danger 5           # stricter rules
```

Output: `runs/monitor/<name>/` with annotated images (or `monitor.mp4`) and `log.csv` (one row per worker per frame, with track ID, risk level, distance and PPE status).

Limitation: distance comes from a single camera without calibration, so it is an estimate; it is least accurate when the worker and the machine are at very different depths in the scene.

## Setup (Mac)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the equipment model, first download `heavy-equipmentv1iyolov11.ndjson` from the dataset page into this folder.

Open the folder in VS Code, open `ppe.ipynb` or `equipment.ipynb`, choose the `.venv` kernel (top right), and run the cells in order.
Training uses the Mac GPU (`mps`) automatically.

## Folder layout

```
ppe.ipynb          training + evaluation notebook
ppe.yaml           dataset config
equipment.ipynb    equipment model notebook
monitor.py         combines both models: tracking + proximity + graded risk
weights/           trained models (ppe_best.pt, equipment_best.pt)
results/ppe/       plots and metrics for the report
results/equipment/ plots and metrics for the report
datasets/          downloaded data   (not on GitHub)
runs/              full training runs (not on GitHub)
```

## Results

See `metrics.txt` and the plots in `results/ppe/` and `results/equipment/`.
