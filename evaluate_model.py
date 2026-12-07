"""Evaluate a saved model on its original, verified split; generate honest reports."""

import argparse
import csv
import json
import time
from pathlib import Path

from config import DATA_DIR, MODEL_DIR, REPORT_DIR, SEED
from utils.preprocessing import load_arrays, verify_manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0,1].")
    from utils.modeling import configure

    configure(SEED, args.cpu)
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        classification_report,
        confusion_matrix,
        log_loss,
    )

    from utils.inference import Recognizer

    recognizer = Recognizer(args.model_dir)
    manifest = json.loads(
        (args.model_dir / "split_manifest.json").read_text(encoding="utf-8")
    )
    if manifest["labels"] != recognizer.labels:
        raise ValueError("Manifest labels and model label map differ.")
    verify_manifest(manifest, args.data_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    names = [entry["english"] for entry in recognizer.labels]
    indices = list(range(len(names)))
    threshold = (
        recognizer.threshold if args.threshold is None else args.threshold
    )
    metrics, predictions, timing = {}, [], []
    test_truth, test_pred = None, None
    for split in ["train", "validation", "test"]:
        rows = [r for r in manifest["rows"] if r["split"] == split]
        x, y = load_arrays(
            rows, args.data_dir, recognizer.labels, recognizer.size
        )
        probabilities = []
        for image in x:
            tick = time.perf_counter()
            probabilities.append(recognizer.probabilities_from_array(image))
            if split == "test":
                timing.append(time.perf_counter() - tick)
        probabilities = np.asarray(probabilities)
        predicted = np.argmax(probabilities, axis=1)
        report = classification_report(
            y,
            predicted,
            labels=indices,
            target_names=names,
            output_dict=True,
            zero_division=0,
        )
        accepted = np.max(probabilities, axis=1) >= threshold
        metrics[split] = {
            "samples": len(y),
            "accuracy": float(accuracy_score(y, predicted)),
            "loss": float(log_loss(y, probabilities, labels=indices)),
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"],
            "classification_report": report,
            "threshold_coverage": float(accepted.mean()),
            "accepted_accuracy": float(
                accuracy_score(y[accepted], predicted[accepted])
            )
            if accepted.any()
            else None,
            "correct_and_accepted_fraction": float(
                ((predicted == y) & accepted).mean()
            ),
        }
        if split == "test":
            test_truth, test_pred = y, predicted
            for i, row in enumerate(rows):
                predictions.append(
                    {
                        "path": row["path"],
                        "group": row["group"],
                        "true_label": names[int(y[i])],
                        "predicted_label": names[int(predicted[i])],
                        "confidence": float(probabilities[i].max()),
                        "accepted": bool(accepted[i]),
                        "correct": bool(y[i] == predicted[i]),
                    }
                )
    matrix = confusion_matrix(test_truth, test_pred, labels=indices)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(
        ax=ax, colorbar=False
    )
    ax.set_title("Held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(args.report_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    for filename, records in [
        ("test_predictions.csv", predictions),
        (
            "incorrect_predictions.csv",
            [r for r in predictions if not r["correct"]],
        ),
    ]:
        with (args.report_dir / filename).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(records)
    with (args.report_dir / "classification_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["class", "precision", "recall", "f1-score", "support"]
        )
        for name, values in metrics["test"]["classification_report"].items():
            if isinstance(values, dict):
                writer.writerow(
                    [name]
                    + [
                        values[key]
                        for key in [
                            "precision",
                            "recall",
                            "f1-score",
                            "support",
                        ]
                    ]
                )
    # The chosen history lives with the original training report directory.
    history_path = args.model_dir / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        for metric, filename in [
            ("accuracy", "accuracy_graph.png"),
            ("loss", "loss_graph.png"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(
                range(1, len(history[metric]) + 1),
                history[metric],
                label="Training (augmented)",
            )
            ax.plot(
                range(1, len(history["val_" + metric]) + 1),
                history["val_" + metric],
                label="Validation",
            )
            ax.set(
                xlabel="Epoch",
                ylabel=metric.title(),
                title=f"Training and validation {metric}",
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.report_dir / filename, dpi=160)
            plt.close(fig)
    result = {
        "model_sha256": recognizer.metadata["model_sha256"],
        "metrics": metrics,
        "threshold": threshold,
        "confusion_matrix": matrix.tolist(),
        "incorrect_test_predictions": sum(
            not row["correct"] for row in predictions
        ),
        "latency": {
            "mean_ms": float(np.mean(timing) * 1000),
            "p95_ms": float(np.percentile(timing, 95) * 1000),
            "classifier_only_fps": float(1 / np.mean(timing)),
            "includes": "single-image model call, warmed up; excludes decoding/resizing",
        },
        "webcam_fps": None,
        "limitations": [
            "Signer/session identity unavailable unless supplied in annotations.",
            "Near-duplicate grouping cannot remove all shared-background or temporal leakage.",
            "Test accuracy on this dataset is not evidence of unseen-signer generalization.",
            "Softmax confidence does not reliably reject out-of-distribution gestures.",
            "Webcam end-to-end FPS must be measured by realtime_detection.py.",
            "Static images cannot establish movement-dependent sign identity.",
        ],
    }
    webcam = args.report_dir / "webcam_performance.json"
    if webcam.exists():
        measured = json.loads(webcam.read_text(encoding="utf-8"))
        if measured.get("model_sha256") == result["model_sha256"]:
            result["webcam_fps"] = measured.get("end_to_end_fps")
    write_json(args.report_dir / "evaluation_report.json", result)
    print(
        json.dumps(
            {
                split: {
                    key: val
                    for key, val in values.items()
                    if key != "classification_report"
                }
                for split, values in metrics.items()
            },
            indent=2,
        )
    )
    print(f"Reports saved to {args.report_dir}")


if __name__ == "__main__":
    main()
