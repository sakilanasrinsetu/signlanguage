"""Auditable image validation, duplicate grouping and reproducible splits.

Dataset analysis deliberately uses only Pillow and the Python standard library.
"""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, ImageStat

from config import LABELS, SEED

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read_rgb(path):
    """Decode and orient an image consistently in training and inference."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def pixel_hash(image):
    header = f"{image.width}x{image.height}:RGB:".encode()
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def load_annotations(path):
    if not path:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label"} <= set(reader.fieldnames or []):
            raise ValueError(
                "Annotations require path,label columns and optional group."
            )
        annotations = {}
        for row in reader:
            key = Path(row["path"]).as_posix()
            if key in annotations:
                raise ValueError(f"Duplicate annotation: {key}")
            annotations[key] = row
        return annotations


def inspect_dataset(data_dir, annotations=None, near_rmse=1.0):
    """Retain one copy of exact duplicates; group visually similar images.

    Near-duplicate thumbnail RMSE is a conservative heuristic, not signer identity.
    Group union is transitive and includes annotation-provided session/signer IDs.
    """
    if near_rmse < 0:
        raise ValueError("Near-duplicate RMSE must be nonnegative.")
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    annotated = load_annotations(annotations)
    rows, thumbs, corrupt, duplicates, ignored = [], [], [], [], []
    seen, raw_counts, sizes = {}, Counter(), Counter()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in EXTENSIONS:
            ignored.append(path.relative_to(root).as_posix())
            continue
        relative = path.relative_to(root).as_posix()
        if annotated:
            if relative not in annotated:
                raise ValueError(f"Missing annotation for {relative}")
            label = annotated[relative]["label"].strip().casefold()
            source_group = annotated[relative].get("group", "").strip()
        else:
            label = (
                (
                    path.parent.name
                    if path.parent != root
                    else path.stem.split("_")[0]
                )
                .strip()
                .casefold()
            )
            source_group = ""
        if not label:
            raise ValueError(f"Empty label for {relative}")
        raw_counts[label] += 1
        try:
            with Image.open(path) as original:
                original.verify()
            image = read_rgb(path)
            digest = pixel_hash(image)
            sizes[f"{image.width}x{image.height}"] += 1
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            corrupt.append({"path": relative, "error": str(exc)})
            continue
        if digest in seen:
            other = rows[seen[digest]]
            if other["label"] != label:
                raise ValueError(
                    f"Conflicting labels for duplicate images: {relative}, "
                    f"{other['path']}"
                )
            # Keep all session links even when the duplicate itself is discarded.
            if source_group:
                other["source_groups"].append(source_group)
            duplicates.append(
                {"path": relative, "duplicate_of": other["path"]}
            )
            continue
        seen[digest] = len(rows)
        rows.append(
            {
                "path": relative,
                "label": label,
                "pixel_sha256": digest,
                "source_groups": [source_group] if source_group else [],
            }
        )
        thumbs.append(image.resize((32, 24), Image.Resampling.BILINEAR))
    if len(raw_counts) < 2 or not rows:
        raise ValueError(
            "At least two classes with readable images are required."
        )
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    sessions = {}
    near_pairs = 0
    for i, row in enumerate(rows):
        for group in row["source_groups"]:
            if group in sessions:
                union(i, sessions[group])
            sessions[group] = i
        for j in range(i):
            stats = ImageStat.Stat(ImageChops.difference(thumbs[i], thumbs[j]))
            rmse = (sum(value**2 for value in stats.rms) / 3) ** 0.5
            if rmse <= near_rmse:
                union(i, j)
                near_pairs += 1
    for i, row in enumerate(rows):
        row["group"] = f"group_{find(i):05d}"
    labels = sorted({row["label"] for row in rows})
    class_labels = [
        {
            "index": i,
            "english": label.title(),
            "bangla": LABELS.get(label, label),
        }
        for i, label in enumerate(labels)
    ]
    analysis = {
        "total_images": sum(raw_counts.values()),
        "raw_class_counts": dict(raw_counts),
        "valid_unique_images": len(rows),
        "unique_class_counts": dict(Counter(row["label"] for row in rows)),
        "resolutions": dict(sizes),
        "corrupt_images": corrupt,
        "exact_duplicates": duplicates,
        "ignored_files": ignored,
        "near_duplicate_rmse": near_rmse,
        "near_duplicate_pairs": near_pairs,
        "group_count": len({r["group"] for r in rows}),
        "group_sizes": dict(Counter(row["group"] for row in rows)),
        "has_source_groups": any(row["source_groups"] for row in rows),
        "limitations": [
            "Thumbnail similarity cannot establish signer/session identity.",
            "Unknown signer/session provenance limits generalization claims.",
        ],
    }
    return rows, class_labels, analysis


def split_dataset(rows, seed=SEED, attempts=600):
    """Search reproducible group assignments approximating 70/15/15 per class.

    Group integrity takes precedence over exact ratios. Fail rather than fall back
    to an image-level split if independent groups cannot represent every class.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    labels = sorted({r["label"] for r in rows})
    for label in labels:
        count = sum(
            any(r["label"] == label for r in group)
            for group in groups.values()
        )
        if count < 3:
            raise ValueError(
                f"{label}: only {count} independent groups; need at least "
                "three. Collect more sessions; do not weaken leakage controls."
            )
    totals = Counter(r["label"] for r in rows)
    targets = [0.70, 0.15, 0.15]
    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(attempts):
        items = list(groups.items())
        rng.shuffle(items)
        # Large groups first, with randomized order among comparable sizes.
        items.sort(key=lambda item: -len(item[1]) * rng.uniform(0.8, 1.2))
        counts = [Counter() for _ in targets]
        assignment = {}
        for group, members in items:
            addition = Counter(row["label"] for row in members)
            costs = []
            for split in range(3):
                cost = sum(
                    (
                        (
                            counts[split][label]
                            + addition[label]
                            - totals[label] * targets[split]
                        )
                        ** 2
                        - (
                            counts[split][label]
                            - totals[label] * targets[split]
                        )
                        ** 2
                    )
                    / max(1, totals[label] * targets[split])
                    for label in labels
                )
                costs.append(cost)
            split = min(range(3), key=lambda k: costs[k])
            counts[split].update(addition)
            assignment[group] = split
        if any(count[label] == 0 for count in counts for label in labels):
            continue
        score = sum(
            (counts[s][label] / totals[label] - targets[s]) ** 2
            for s in range(3)
            for label in labels
        )
        if score < best_score:
            best, best_score = assignment, score
    if best is None:
        raise ValueError(
            "Unable to split groups with all classes in every partition."
        )
    names = ["train", "validation", "test"]
    return [dict(row, split=names[best[row["group"]]]) for row in rows]


def prepare(data_dir, report_dir, annotations=None, near_rmse=1.0, seed=SEED):
    rows, labels, analysis = inspect_dataset(data_dir, annotations, near_rmse)
    report_dir = Path(report_dir)
    # Preserve analysis even if the grouping makes splitting impossible.
    write_json(report_dir / "dataset_analysis.json", analysis)
    rows = split_dataset(rows, seed)
    analysis["split_counts"] = {
        name: dict(Counter(r["label"] for r in rows if r["split"] == name))
        for name in ["train", "validation", "test"]
    }
    write_json(report_dir / "dataset_analysis.json", analysis)
    manifest = {
        "seed": seed,
        "data_dir": str(Path(data_dir).resolve()),
        "labels": labels,
        "rows": rows,
    }
    write_json(report_dir / "split_manifest.json", manifest)
    return manifest


def verify_manifest(manifest, data_dir):
    """Reject modified input files and group/hash overlap before evaluation."""
    groups, hashes = {}, {}
    for row in manifest["rows"]:
        for mapping, key in [
            (groups, row["group"]),
            (hashes, row["pixel_sha256"]),
        ]:
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError(f"Data leakage across splits: {row['path']}")
            mapping[key] = row["split"]
        if (
            pixel_hash(read_rgb(Path(data_dir) / row["path"]))
            != row["pixel_sha256"]
        ):
            raise ValueError(f"Dataset changed since training: {row['path']}")


def image_array(image, size):
    import numpy as np

    return np.asarray(
        image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32
    )


def load_arrays(rows, data_dir, labels, size):
    import numpy as np

    indices = {entry["english"].casefold(): entry["index"] for entry in labels}
    x = np.stack(
        [
            image_array(read_rgb(Path(data_dir) / row["path"]), size)
            for row in rows
        ]
    )
    y = np.array([indices[row["label"]] for row in rows], dtype=np.int32)
    return x, y
