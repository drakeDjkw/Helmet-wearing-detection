# Split strategy

**Branch:** Our team trains the model. We fine-tune a pretrained YOLOv8s.

**Training and evaluation data:** We keep the three splits of the Roboflow export `WearHelmetDetection.v1i.yolov8`. First, the mislabelled source (file names that are only digits, `^\d+_jpg\.rf\.`) is moved out of `valid` (1,417 images) and `test` (710 images). After that the splits hold 7,262 / 1,666 / 1,026 images. From each split we draw a fixed-seed sample (`random_state=42`, from a sorted file list), keeping the original split boundaries.

* **Training sample:** 3,000 images from `train`. The model is fitted on these.
* **Validation sample:** 1,000 images from `valid`. It is used only during training, to choose the best epoch (epoch 25 of 25). Early stopping (patience 20) was set but did not trigger.
* **Test sample:** 800 images from `test`. It is held out. It is not used to fit the model, choose the model, or adjust any setting, and it is scored once after training. Its mAP50 (0.792) is the baseline result.

**Split method:** Random, at the image level, as supplied with the Roboflow export. The split is not grouped by source photo, site or camera.

| Split | Full split | Sample | Objects in sample | Head_without_helmet | Helmet_only | Helmet_with_head |
|---|---|---|---|---|---|---|
| Train | 7,262 | 3,000 | 8,435 | 23.2% (full 24.5%) | 19.1% (full 17.6%) | 57.6% (full 57.9%) |
| Validation | 1,666 | 1,000 | 3,593 | 26.1% (full 26.7%) | 9.1% (full 8.5%) | 64.8% (full 64.8%) |
| Test | 1,026 | 800 | 2,227 | 21.8% (full 20.8%) | 17.2% (full 19.6%) | 61.0% (full 59.6%) |

All three samples stay close to their full splits: training within 1.50 percentage points, validation within 0.64 and test within 2.43 (the largest gap is `Helmet_only` in the test sample, 17.15% against 19.58%). Samples are drawn by image, so a few crowded images can shift the totals. The share of `Helmet_only` also differs between the full splits themselves (17.6% / 8.5% / 19.6%).

**Does the evaluation resemble future input?** Partly. The images show construction workers and people with or without helmets, photographed at various distances, often several per image. They come from two sources: public hard-hat photographs (about 416 × 416 px) and web images collected by the author with Bing and Baidu searches (sizes from 320 px up to 7,360 px wide). Neither source is footage from fixed site cameras. Unlike the earlier data, the splits now contain images without any labelled object (18.8% of training images; 126 of the 800 test images), so the test sample includes some scenes without people. Still, these are photographs, not CCTV frames, which is a limitation for deployment on a real site.

**Limitations of this evaluation:**

* **Possible leakage.** The file names keep the original image name (`hard_hat_workers<N>_png.rf.<hash>`, `helmet_with_head_<N>_jpg.rf.<hash>`). Roboflow exports can contain several augmented copies of one source image, and a random image-level split could place copies of the same photo in both training and test, which would make the score optimistic. This has not yet been checked.
* **Training split not filtered.** The mislabelled-source rule has been applied to `valid` and `test` only, not to `train`.
* **Sample size.** 800 of the 1,026 available test images were used. The violation class has 486 test boxes in about 150 images, so its false-negative rate (31.1%) has a confidence interval of several percentage points.
* **Validation and test disagree per class.** `Head_without_helmet` scores 0.790 mAP50 on validation and 0.688 on test, while `Helmet_only` goes the other way (0.651 and 0.788). The scores depend strongly on which images a sample contains.