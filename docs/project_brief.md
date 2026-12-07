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

YOLOv8s, fine-tuned from `yolov8s.pt` for 25 epochs at 640 px on a 3,000-image training sample (Apple M4, MPS), scored once on a 300-image test sample (914 objects):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **All** | 0.795 | 0.800 | 0.817 | 0.604 |
| Head_without_helmet | 0.754 | 0.735 | 0.748 | 0.495 |
| Helmet_only | 0.758 | 0.780 | 0.795 | 0.597 |
| Helmet_with_head | 0.873 | 0.885 | 0.909 | 0.721 |

The model misses 57 of 221 heads without a helmet (false-negative rate 25.8%), against a proposed target of under 10%. It does not meet the acceptance check yet. Model size: 21.5 MB.

Source: `notebook/Helmet_wear_detection.ipynb`.