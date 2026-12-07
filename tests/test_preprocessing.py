"""Dataset integrity regression tests, including transitive session grouping."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from utils.preprocessing import (
    inspect_dataset,
    pixel_hash,
    read_rgb,
    split_dataset,
    verify_manifest,
)


class DatasetTests(unittest.TestCase):
    def test_real_dataset_counts_and_no_leakage(self):
        rows, labels, report = inspect_dataset(
            Path(__file__).resolve().parents[1] / "images"
        )
        self.assertEqual(report["total_images"], 680)
        self.assertEqual(len(rows), 673)
        self.assertEqual(len(labels), 4)
        split = split_dataset(rows)
        self.assertEqual(split, split_dataset(rows))
        groups, hashes = {}, {}
        for row in split:
            groups.setdefault(row["group"], set()).add(row["split"])
            hashes.setdefault(row["pixel_sha256"], set()).add(row["split"])
        self.assertTrue(all(len(value) == 1 for value in groups.values()))
        self.assertTrue(all(len(value) == 1 for value in hashes.values()))
        for name in ["train", "validation", "test"]:
            self.assertEqual(
                len({r["label"] for r in split if r["split"] == name}), 4
            )

    def test_duplicate_label_conflict_is_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in ["book", "father"]:
                Image.new("RGB", (20, 20), "red").save(root / f"{label}_1.png")
            with self.assertRaisesRegex(ValueError, "Conflicting labels"):
                inspect_dataset(root)

    def test_corruption_and_duplicate_session_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename, color in [
                ("book_1.png", "red"),
                ("book_2.png", "red"),
                ("book_3.png", "green"),
                ("father_1.png", "blue"),
            ]:
                Image.new("RGB", (20, 20), color).save(root / filename)
            (root / "father_bad.png").write_bytes(b"not an image")
            annotations = root / "annotations.csv"
            with annotations.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["path", "label", "group"])
                writer.writerows(
                    [
                        ["book_1.png", "book", "session_a"],
                        ["book_2.png", "book", "session_b"],
                        ["book_3.png", "book", "session_b"],
                        ["father_1.png", "father", "session_c"],
                        ["father_bad.png", "father", "session_d"],
                    ]
                )
            rows, _, report = inspect_dataset(root, annotations)
            self.assertEqual(len(report["corrupt_images"]), 1)
            books = [row for row in rows if row["label"] == "book"]
            self.assertEqual(books[0]["group"], books[1]["group"])
            with self.assertRaisesRegex(ValueError, "independent groups"):
                split_dataset(rows)

    def test_modified_data_and_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (20, 20), "red").save(root / "book.png")
            row = {
                "path": "book.png",
                "pixel_sha256": pixel_hash(read_rgb(root / "book.png")),
                "group": "same",
                "split": "train",
            }
            manifest = {"rows": [row, dict(row, split="test")]}
            with self.assertRaisesRegex(ValueError, "leakage"):
                verify_manifest(manifest, root)
            Image.new("RGB", (20, 20), "blue").save(root / "book.png")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_manifest({"rows": [row]}, root)


if __name__ == "__main__":
    unittest.main()
