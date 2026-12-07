# Project decisions

## Lab 03 — Acceptance

All measured values below come from `notebook/Helmet_wear_detection.ipynb` and the test confusion matrix in `reports/runs/detect/val/`. The current run used YOLOv8s, 25 epochs, 640 px input, a 3,000-image training sample and a 1,000-image validation sample, an Apple M4 (MPS), and was scored on the 800-image test sample (2,227 objects). Proposed thresholds are marked as **proposed** and have not been met or tested.

### Decision after the baseline

**Decision:** Simplify

**Reason:** The decision was made on the first baseline (1,000-image sample, earlier data), where `Helmet_only` reached only 0.157 mAP50 (recall 0.211, 19 test boxes) and made up about 2% of the labels. We kept the project direction but simplified what the first version reports: it answers one question per detected head, is a helmet being worn or not?

**Still valid after the current run.** With the new data, `Helmet_only` is now 15.9% of the labels and reaches 0.788 mAP50 on 382 test boxes, so it can be evaluated. It still stays out of alerts and compliance figures, but for a different reason: a helmet that nobody wears says nothing about whether a worker is protected. The violation class is now the weakest (0.688 mAP50, against 0.900 for `Helmet_with_head`).

The user (site safety officer), the input (images of construction scenes) and the next action (review the flagged frame, then speak to the worker) stay as described in `project_brief.md`.

### Required behavior

- **Normal input:** A readable image or video frame (JPG or PNG) of a work area. The system returns one box per detected head, with its class and confidence. A frame with at least one `Head_without_helmet` box at or above the alert cutoff is flagged for the safety officer, with the box drawn on the image and a count of compliant and non-compliant heads. The officer opens the frame, confirms the violation and speaks to the worker or crew supervisor.
- **Invalid input:** A file that cannot be decoded as an image, is empty, or is not an image format. The system returns no detections and rejects the input with a reason ("file could not be read as an image"), and logs it. A frame in which no heads are detected is reported as **"no people detected"**, never as "compliant". Workers may be present whose heads the model did not find, so an empty result carries no information about compliance. (The current training data does include scenes without people: 18.8% of training images have an empty label file.)
- **Valid input with an uncertain result:** A `Head_without_helmet` box with confidence below the alert cutoff but above a lower review cutoff, or a head that receives both a `Head_without_helmet` and a `Helmet_with_head` box. The system does not raise an alert and does not count the head as compliant. It places the frame in a review queue marked "uncertain: check by eye". The officer decides from the image. Both cutoff values are **not set yet**. They will be chosen on the validation sample, not on the test sample.

### One quality that matters

- **Response time.** An alert is only useful while the worker is still in the area. The figures measured so far come from batched evaluation, not from single frames: 2.2 ms inference plus 15.3 ms post-processing per image on the M4 GPU (MPS, validation at the end of training), and 213.7 ms inference per image on the M4 CPU (the test evaluation, which did not set a device). In the app's webcam page, the same laptop processed about 24 frames per second. They leave out image loading and drawing, so they do not represent the time a user would wait. **Target: not set yet.** What to measure first: end-to-end `predict()` time for a single frame, from file to returned boxes, on the device that would run the system. We also need to know how often the site cameras deliver frames, and how quickly the safety officer needs an alert.

### One acceptance check

- **Important failure:** A worker without a helmet is not flagged, either because the head is missed entirely or because it is labelled `Helmet_with_head`. In both cases the officer is never shown the violation.
- **Metric that would show this failure:** False-negative rate for `Head_without_helmet`: the share of true `Head_without_helmet` boxes that the system does not report as `Head_without_helmet` (missed as background, or given another class) at the chosen alert cutoff.
  - *Measured baseline (test sample, confusion matrix at confidence 0.25):* 486 true `Head_without_helmet` boxes. Of these, 335 were detected correctly, 119 were missed as background and 32 were labelled `Helmet_with_head`. False-negative rate = 151 / 486 = **31.1%**. At the app's alert cutoff (0.50) the test recall curve gives a recall of about 0.60, so about 40% of these heads raise no alert (about 9% go to review instead). On the validation sample the rate is 205 / 936 = 21.9%. (The first baseline measured 39 / 184 = 21.2% on the earlier data; the two figures come from different test sets and cannot be compared directly.)
- **Preliminary acceptance threshold:** **Proposed:** false-negative rate for `Head_without_helmet` below **10%** in a later evaluation, while the false-alarm count stays low enough for one officer to review. The false-alarm limit is **not set yet**.
- **Where will we check it?** On the held-out test sample, scored once after the alert cutoff has been fixed on the validation sample. If the leakage check (below) finds shared source images, we will check it on a regrouped test split instead. Later, we will also check it on labelled frames from a real site camera, if we can obtain them.
- **Why this number for now?** The baseline misses about one violation in three. Because every alert is reviewed by a person, a false alarm costs the officer a few seconds, while a missed violation leaves a worker unprotected. We therefore accept more false alarms in exchange for fewer misses. Below 10% means the officer would see at least nine of every ten violations. The value is a starting point for discussion, not a safety standard.
- **Evidence still missing:**
  - A leakage check: whether copies of the same source photo (`hard_hat_workers<N>`, or one web photo exported several times) appear in both training and test.
  - The uncertainty of the estimate: 486 boxes in about 150 images is a small sample, and the full test split (1,026 images) has not been used.
  - The false-negative rate on images that resemble real site cameras (high angles, night, low resolution). The current images appear to be photographs, not CCTV frames.
  - A false-alarm rate on frames without people. The test sample now has 126 such images, but this rate has not been measured. On the test sample, 131 `Head_without_helmet` boxes matched no object.
  - A breakdown of the 151 misses by head size and occlusion, to find out which cases cause them.

### Failure cases

| Area | What could go wrong and why it matters | How would we notice it? | Planned response |
| --- | --- | --- | --- |
| Data or input | Site camera frames differ from the training photos (high CCTV angle, night, rain, low resolution, empty scenes). Misses and false alarms rise without warning. | False-negative and false-alarm rates on a small labelled set from the target camera. A jump in alerts on frames that the officer marks "no one there". | Before use, score a labelled sample from each camera. Add frames from that camera, including empty ones, to training. Mark frames from unchecked cameras "not evaluated". |
| Model behavior | A worker without a helmet is missed or labelled `Helmet_with_head`: a small, distant or partly hidden head, or one with a hood or cap (**the acceptance-check failure**). | `Head_without_helmet` false-negative rate on the test sample (now 31.1%). The confusion-matrix row for that class. Officer spot checks of unflagged frames. | Lower the alert cutoff for this class, chosen on validation. Send borderline boxes to the review queue. Retrain on the full training set with more examples of the missed cases. |
| Integration or workflow | The same worker triggers an alert on every frame, or false alarms pile up, so the officer starts ignoring alerts. A frame with no detections is shown as "compliant". | A growing review queue. A high share of alerts dismissed by the officer. Frames with zero detections counted in compliance figures. | Done in the app: video and webcam alerts are grouped into events (3 of the last 5 processed frames, 10 s pause after an alert clears; `app/Alerting.py`), and "no people detected" is shown separately from "compliant". Still to do: group by camera, and track the dismissal rate as a workflow metric. |