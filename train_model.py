"""Train MobileNetV2 candidates using validation only; reserve test for evaluation."""

import argparse
import hashlib
import shutil
from pathlib import Path

from config import DATA_DIR, IMAGE_SIZE, MODEL_DIR, REPORT_DIR, SEED, THRESHOLD
from utils.preprocessing import load_arrays, prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--near-rmse", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=[0.001, 0.0003]
    )
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument(
        "--alpha", type=float, choices=[0.35, 0.5, 0.75, 1.0], default=0.35
    )
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.fine_tune_epochs < 0
        or args.batch_size < 1
        or args.image_size < 32
        or not 0 <= args.dropout < 1
        or not 0 < args.threshold <= 1
        or args.threads < 1
        or any(rate <= 0 for rate in args.learning_rates)
    ):
        parser.error(
            "Invalid epoch, batch, image size, dropout, threshold, thread or learning rate."
        )
    from utils.modeling import build_model, configure, make_dataset

    tf = configure(args.seed, args.cpu, args.threads)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    # Artifacts form a bundle; prevent silently overwriting an existing trained run.
    if (args.model_dir / "best_model.keras").exists():
        parser.error(
            "Model already exists. Choose a new --model-dir and --report-dir for a new run."
        )
    manifest = prepare(
        args.data_dir,
        args.report_dir,
        args.annotations,
        args.near_rmse,
        args.seed,
    )
    labels = manifest["labels"]
    train_rows = [r for r in manifest["rows"] if r["split"] == "train"]
    val_rows = [r for r in manifest["rows"] if r["split"] == "validation"]
    x_train, y_train = load_arrays(
        train_rows, args.data_dir, labels, args.image_size
    )
    x_val, y_val = load_arrays(
        val_rows, args.data_dir, labels, args.image_size
    )
    import numpy as np

    counts = np.bincount(y_train, minlength=len(labels))
    class_weights = {
        i: len(y_train) / (len(labels) * int(count))
        for i, count in enumerate(counts)
    }
    trials = []
    best_loss, best_path, best_history = float("inf"), None, None
    for trial, rate in enumerate(args.learning_rates):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        model = build_model(
            args.image_size, len(labels), args.dropout, rate, args.alpha
        )
        checkpoint = args.model_dir / f"trial_{trial}.keras"
        train_ds = make_dataset(
            x_train, y_train, args.batch_size, True, args.seed
        )
        val_ds = make_dataset(x_val, y_val, args.batch_size)

        def callbacks(path):
            return [
                tf.keras.callbacks.ModelCheckpoint(
                    str(path), monitor="val_loss", save_best_only=True
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
                ),
                tf.keras.callbacks.TerminateOnNaN(),
            ]

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            class_weight=class_weights,
            callbacks=callbacks(checkpoint),
            verbose=2,
        )
        combined = {
            key: list(values) for key, values in history.history.items()
        }
        chosen = checkpoint
        model = tf.keras.models.load_model(checkpoint)
        loss, accuracy = model.evaluate(val_ds, verbose=0)
        if args.fine_tune_epochs:
            backbone = next(
                layer
                for layer in model.layers
                if isinstance(layer, tf.keras.Model)
            )
            backbone.trainable = True
            for layer in backbone.layers[:-20]:
                layer.trainable = False
            for layer in backbone.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            model.compile(
                optimizer=tf.keras.optimizers.Adam(rate * 0.05),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            fine_path = args.model_dir / f"trial_{trial}_fine.keras"
            fine = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.fine_tune_epochs,
                class_weight=class_weights,
                callbacks=callbacks(fine_path),
                verbose=2,
            )
            for key, values in combined.items():
                values.extend(fine.history.get(key, []))
            fine_model = tf.keras.models.load_model(fine_path)
            fine_loss, fine_acc = fine_model.evaluate(val_ds, verbose=0)
            if fine_loss < loss:
                loss, accuracy, chosen = fine_loss, fine_acc, fine_path
        trials.append(
            {
                "learning_rate": rate,
                "validation_loss": float(loss),
                "validation_accuracy": float(accuracy),
                "checkpoint": chosen.name,
            }
        )
        write_json(args.report_dir / f"history_trial_{trial}.json", combined)
        if loss < best_loss:
            best_loss, best_path, best_history = loss, chosen, combined
    destination = args.model_dir / "best_model.keras"
    shutil.copy2(best_path, destination)
    write_json(args.model_dir / "class_labels.json", labels)
    # Copy the split into the model bundle so later analyses cannot change its test set.
    write_json(args.model_dir / "split_manifest.json", manifest)
    write_json(args.report_dir / "training_history.json", best_history)
    write_json(args.model_dir / "training_history.json", best_history)
    metadata = {
        "architecture": "MobileNetV2",
        "image_size": args.image_size,
        "alpha": args.alpha,
        "threshold": args.threshold,
        "seed": args.seed,
        "input": "EXIF-oriented RGB, PIL bilinear square resize, float32 [0,255]",
        "normalization": "Embedded Rescaling to [-1,1]",
        "trials": trials,
        "selected_checkpoint": best_path.name,
        "test_used_for_selection": False,
        "model_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "report_dir": str(args.report_dir.resolve()),
    }
    write_json(args.model_dir / "metadata.json", metadata)
    print(
        f"Saved model bundle: {args.model_dir}. Run evaluate_model.py for held-out metrics."
    )


if __name__ == "__main__":
    main()
