# Project brief

## User and task

**User:** a site safety officer responsible for several work areas on a construction site.

**Task:** check whether workers are wearing safety helmets. Walking the site or watching camera feeds by eye does not scale across work areas and shifts. The system looks at images or video frames of a work area, finds every head, and flags frames where a worker has no helmet.

**Next action:** the officer opens the flagged frame, confirms the violation and speaks to the worker or crew supervisor. Every alert is reviewed by a person; the system does not make the final decision.

## Model output

One box per detected head or helmet, with a class and a confidence:

| ID | Class | Meaning | Used for alerts |
|---|---|---|---|
| 0 | `Head_without_helmet` | A visible head with no helmet | Yes: raises an alert |
| 1 | `Helmet_only` | A helmet that is not on a head | No: shown only |
| 2 | `Helmet_with_head` | A head wearing a helmet | Counted as compliant |

Each frame is then reported as **Violation**, **Uncertain: check by eye**, **No people detected** or **Compliant** (see [`project_decisions.md`](project_decisions.md)).

## Data

Roboflow export `WearHelmetDetection.v1i.yolov8` (YOLO format), built from public hard-hat photographs and web images collected by the author. After removing a mislabelled source from `valid` and `test`, it holds 9,954 images and 28,426 labelled objects (7,262 / 1,666 / 1,026 images in train / valid / test). `Helmet_with_head` makes up about 60% of the objects. How the data is split and sampled is described in [`split_strategy.md`](split_strategy.md).

## Current results

YOLOv8s, fine-tuned from `yolov8s.pt` for 25 epochs at 640 px on a 3,000-image training sample (Apple M4, MPS), with the checkpoint chosen on a 1,000-image validation sample and scored once on an 800-image test sample (2,227 objects):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **All** | 0.801 | 0.759 | 0.792 | 0.628 |
| Head_without_helmet | 0.730 | 0.669 | 0.688 | 0.487 |
| Helmet_only | 0.787 | 0.746 | 0.788 | 0.689 |
| Helmet_with_head | 0.887 | 0.862 | 0.900 | 0.707 |

The model misses 151 of 486 heads without a helmet (false-negative rate 31.1% at confidence 0.25; about 40% are not alerted at the app's 0.50 alert cutoff), against a proposed target of under 10%. It does not meet the acceptance check yet. Model size: 21.5 MB.

Sources: `reports/runs/detect/YOLOv8s/` and `reports/runs/detect/val/`; see the README for details.
