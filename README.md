# Bangla Sign Language Recognition

Python programs for four **static gesture classes**: Book (বই), Father (বাবা), Pen (কলম), and Uncle (চাচা). Image and webcam recognition use the same saved MobileNetV2 model, class map, RGB decoding, resize and embedded normalization.

## Dataset findings

The actual dataset is flat: `images/book_001.png`, `images/father_001.png`, etc. The loader reads these filename prefixes; it also supports class folders and explicit CSV annotations. Original images are preserved.

| Class | Original images | Unique readable images |
| --- | ---: | ---: |
| Book | 170 | 169 |
| Father | 170 | 169 |
| Pen | 170 | 168 |
| Uncle | 170 | 167 |
| Total | 680 | 673 |

All 680 originals decode successfully as RGB at 640×480. Seven pixel-identical copies are excluded, with their originals recorded in `reports/dataset_analysis.json`. Counts are measured by the loader, not assumed.

Many images share backgrounds and closely related poses. At the default near-duplicate threshold, 1,313 similar pairs form 241 connected groups. The reproducible split is:

| Partition | Book | Father | Pen | Uncle | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 118 | 119 | 118 | 117 | 472 |
| Validation | 26 | 25 | 25 | 25 | 101 |
| Testing | 25 | 25 | 25 | 25 | 100 |

These are approximately 70/15/15, with whole groups kept together. Near duplicates are defined conservatively as RGB RMSE ≤1 intensity unit after a 32×24 thumbnail resize. Connected components enforce transitive grouping, including across classes. Exact duplicates use SHA-256 over oriented RGB pixels and dimensions; conflicting duplicate labels fail immediately. Annotation groups are unioned with similarity groups, including links from discarded duplicates.

**These splits are exploratory, not a signer-independent benchmark.** Filenames provide no signer/session identity. A broader RMSE threshold of 3 joins almost whole classes, preventing a valid three-way split. The default threshold captures the closest copies but cannot prevent all correlated frames or shared-background leakage. Supply real signer/session IDs and collect more independent recordings for defensible accuracy. The program fails if fewer than three groups per class remain; it never silently falls back to image-level splitting.

## Installation

Use **Python 3.11 or 3.12**. The host's Python 3.14 is unsuitable for these pinned packages. On Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_assets.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate `.venv\Scripts\activate`. Install a desktop OpenCV build (provided by `opencv-contrib-python`); do not install a second conflicting `opencv-python` or headless wheel in this environment. Linux webcam/display use may need distribution packages for `libGL`, GLib and a working desktop session.

The first training run downloads official ImageNet MobileNetV2 weights; `download_assets.py` downloads the official MediaPipe hand-landmarker model. Later runs can work offline with those assets cached. Bundled Noto Sans Bengali and the Latin Noto Sans fallback are licensed under the SIL OFL in `fonts/OFL.txt`. Pillow needs RAQM/HarfBuzz for Bengali shaping; the renderer checks this and fails clearly rather than rendering broken conjuncts. Official Pillow wheels generally include it. Use `--font /path/to/Bengali.ttf` to change the font.

TensorFlow uses available supported GPUs automatically. `--cpu` disables GPU execution. For an NVIDIA Linux setup, consult the TensorFlow installation guide and use the matching CUDA dependencies (`tensorflow[and-cuda]==2.18.1`); GPU drivers are not installed by this project. Four CPU threads are used by default to limit overhead. Fixed seeds and deterministic TensorFlow operations improve repeatability; different package versions/hardware can still change results.

## Run

```bash
# Validation, duplicate report and split only; needs Pillow, not TensorFlow.
python analyze_dataset.py

# Two validation-selected learning rates, frozen-backbone training and fine tuning.
python train_model.py

# Held-out metrics, plots and error analysis.
python evaluate_model.py

# Image output, bilingual labels and confidence; press a key to close the display.
python image_detection.py --image images/book_001.png

# Headless image inference.
python image_detection.py --image images/book_001.png --no-display --output outputs/book.png

# Webcam: Q exits, no-hand frames reset smoothing.
python realtime_detection.py
```

A dataset image is useful for a smoke test; it is not an independent demonstration of generalization. For real testing, use unseen people, backgrounds, lighting and cameras.

Common controls:

```bash
python train_model.py --cpu --epochs 20 --fine-tune-epochs 5 --batch-size 32
python train_model.py --model-dir models/run2 --report-dir reports/run2 --learning-rates 0.001 0.0003
python image_detection.py --image example.jpg --threshold 0.85 --cpu
python realtime_detection.py --camera 0 --window 5 --infer-every 2 --mirror --cpu
```

An existing `best_model.keras` is protected from overwrite. Select a new model/report directory for another experiment, and pass that model directory to evaluation and detection. `--infer-every` skips classifier calls but still checks hands on every frame; a lost hand immediately clears the cached prediction and smoothing window. Mirroring affects only the display, so model input still matches the original dataset orientation. Webcam metrics are saved on exit to `reports/webcam_performance.json`.

Use `--help` on each script for all options. Invalid model files, missing assets, image decoding errors and camera failures raise explicit errors. `sign_language_recognition.py` forwards to the new training entry point; the original misspelled `requirments.txt` forwards to `requirements.txt`.

## Labels, annotations and grouping

For a flat dataset, the part before the first underscore is the label. For nested datasets, the immediate parent folder is the label. Class indices are sorted deterministically and saved with English/Bangla labels. Both recognition programs read that saved map; adding classes does not require changing either program.

For more reliable splits, provide a CSV with paths relative to `--data-dir`:

```csv
path,label,group
Book/person01_frame001.png,book,signer01
Father/person01_frame002.png,father,signer01
Book/person02_frame001.png,book,signer02
```

This illustrates the schema; an actual CSV must cover every image, with enough independent groups per class for all partitions. Use signer IDs for unseen-signer evaluation or session IDs for unseen-session evaluation; do not give each frame its own group. Groups are global across labels. Flat filenames alone do not establish recording provenance. If supplied annotations and near-duplicate similarity connect everything, acquire more independent data.

```bash
python train_model.py --annotations annotations.csv --data-dir images
```

Add Bengali names for new labels to `config.LABELS` before training; otherwise their saved Bengali field falls back to the class name. Save and use the resulting model bundle together.

## Architecture and methodology

MobileNetV2 at 160×160 with width multiplier 0.35 is the initial lightweight approach. It reuses ImageNet visual features, has a small four-class softmax head, and is practical on CPU. A CNN trained from scratch has much less prior knowledge for 673 unique images. EfficientNetB0 is a viable comparison with higher resource cost; a larger backbone is not assumed to improve this dataset. MobileNetV3 is another useful future benchmark.

A landmark classifier can be faster and less background-dependent, but it relies on successful detection of small or occluded hands and must represent two-hand geometry. Book includes two closely placed hands. Therefore MediaPipe currently gates webcam predictions and draws both hands, while the classifier receives the **whole frame** consistently in training, image inference and webcam inference. It does not train on full frames and infer on untrained crops. Hand-detection failures can still suppress a valid gesture. A future landmark or hybrid classifier should be compared under the same independent splits, including detection-failure rates; it has not been benchmarked here.

Inference traces the saved model once with `tf.function` to avoid per-layer Python overhead on webcam frames. The saved Keras graph includes RGB `[0,255]` to `[-1,1]` normalization and training-only rotation, translation, zoom and contrast augmentation. Both entry points use EXIF-oriented RGB, Pillow bilinear resize and float32 inputs. No horizontal flipping is used because handedness may change a sign. Augmentation is applied only during training, after splitting. Validation and test images are never augmented.

Training compares learning rates using validation loss only, applies class weights from the training subset, dropout, early stopping, learning-rate reduction and best-model checkpointing. It then optionally unfreezes the last backbone layers at a lower learning rate while keeping pretrained batch normalization frozen. A fine-tuned checkpoint replaces the frozen checkpoint only if validation loss improves. The final test set is not loaded during training or used for threshold selection. This small search is deliberately bounded to limit validation-set overfitting.

`best_model.keras`, `class_labels.json`, `metadata.json`, `training_history.json` and `split_manifest.json` form a bundle. Metadata records input size, default confidence threshold, trials, seeds, package versions and model checksum. Evaluation checks image pixel hashes and partition overlap before reporting results. Training refuses to overwrite an existing final model.

A threshold rejects low-confidence predictions as Unknown Sign (অজানা সংকেত). **Softmax confidence is not a calibrated probability of correctness or reliable novelty detector.** High-confidence errors on unseen gestures are possible. No-hands rejection is handled separately in webcam mode. Add representative non-sign/unknown examples and validate rejection on independent data before deployment. The default 0.75 threshold is configurable and is not claimed to be optimal.

## Reports and interpretation

`reports/dataset_analysis.json` and `split_manifest.json` provide the dataset audit and exact split. After actual training/evaluation, generated artifacts include:

- `evaluation_report.json`: train/validation/test accuracy, loss, macro precision/recall/F1, per-class metrics, threshold coverage and accuracy among accepted predictions, confusion matrix, classifier latency and limitations.
- `classification_report.csv`, `confusion_matrix.png`: test performance by class.
- `accuracy_graph.png`, `loss_graph.png`: training/validation curves for the selected trial, including the fine-tuning phase when run. Training curves include augmentation and dropout; evaluated training accuracy does not.
- `history_trial_*.json`, `training_history.json`: measured epoch histories.
- `test_predictions.csv`, `incorrect_predictions.csv`: file paths, groups, truth, prediction, confidence and rejection status for error review.
- `webcam_performance.json`: actual capture, detection, inference and rendering FPS after a webcam run. Model-only throughput in evaluation excludes those costs and must not be presented as webcam FPS. An unmeasured webcam FPS remains null.

Do not tune repeatedly on the test set. Because the source dataset is strongly correlated, a high score alone cannot demonstrate real-world performance. Inspect errors by group and confidence, and confirm gains on new recordings. No accuracy is guaranteed.

## Verification

```bash
python -m unittest discover -s tests -v
python -m compileall -q config.py utils train_model.py evaluate_model.py image_detection.py realtime_detection.py
```

Tests cover actual dataset counts, reproducible group isolation, duplicate label conflicts, corrupt files, transitive duplicate/session links, modified-data rejection, unknown thresholds, smoothing reset and Bengali text rendering. Hardware webcam testing requires an accessible camera and desktop display.

## Measured local run

Training completed with TensorFlow 2.18.1 and Keras 3.8.0 on CPU. The validation-selected model used learning rate 0.001 and fine tuning. Evaluation of the saved checkpoint produced:

| Metric | Train (472) | Validation (101) | Test (100) |
| --- | ---: | ---: | ---: |
| Accuracy | 100% | 100% | 100% |
| Macro precision / recall / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

Each test class has 25 images; no test misclassifications were observed. All test predictions passed the default 0.75 threshold. These unusually high scores are specific to a small, correlated dataset and should not be interpreted as unseen-signer or deployment accuracy.

Compiled, warmed-up single-image CPU inference averaged **5.45 ms** (95th percentile **6.89 ms**) during this run, excluding decoding, resizing, hand detection, rendering and capture. Timings vary by machine and load. This is model throughput, not measured webcam FPS. No `/dev/video*` camera was available, so live webcam capture and end-to-end FPS remain unverified/null. Native MediaPipe inference was checked outside the execution sandbox: it detected one hand in the two-hand Book sample and no hands in a blank image. This also demonstrates that partial hand-detection failures are possible.

A bilingual image result was saved to `outputs/book_prediction.png` and visually inspected. Seven regression tests, Python compilation and Ruff checks passed. The trained model and detector assets are present locally in `models/`; binary model files and generated image outputs are ignored by Git. To train another run, select new model/report directories as shown above.

## Improving and expanding the system

Collect multiple signers and sessions per class, different skin tones, hand sizes, clothing, camera positions, backgrounds and lighting. Record provenance, obtain appropriate consent, and keep entire people/recordings in one partition. Verify labels with fluent Bangla signers; the provided English/Bangla class names do not independently verify linguistic correctness. Add difficult poses, distractor gestures and background-only examples. Prefer independent examples over more adjacent frames from the same recording.

For alphabets, numbers and additional static words, add labeled folders/images, Bengali label names, then retrain and reevaluate all classes. For movement-dependent signs, static classification cannot distinguish trajectories, timing or direction. Collect labeled video clips and use normalized two-hand landmark sequences with an LSTM/GRU, temporal CNN or small transformer; compare them to video image-feature models. Include missing-landmark masks and signer-held-out splits.

Continuous recognition additionally needs temporal segmentation, idle/non-sign modeling, streaming decoding and sequence metrics (e.g. word error rate), rather than averaging isolated frame labels. Bangla sentence generation needs a separate evaluated language/grammar stage that preserves signer intent. Text-to-speech can consume the resulting Bengali Unicode through an appropriate Bengali TTS engine. Neither temporal recognition nor sentence/TTS quality can be learned or evaluated from these 680 static images alone.

References: [TensorFlow MobileNetV2 preprocessing](https://www.tensorflow.org/api_docs/python/tf/keras/applications/mobilenet_v2/preprocess_input), [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [TensorFlow installation](https://www.tensorflow.org/install/pip).
