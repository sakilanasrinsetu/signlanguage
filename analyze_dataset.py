"""Inspect images and save a leakage-aware split without TensorFlow."""

import argparse

from config import DATA_DIR, REPORT_DIR, SEED
from utils.preprocessing import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--report-dir", type=str, default=str(REPORT_DIR))
    parser.add_argument(
        "--annotations",
        help="CSV: path,label,group (paths relative to data dir)",
    )
    parser.add_argument("--near-rmse", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = prepare(
        args.data_dir,
        args.report_dir,
        args.annotations,
        args.near_rmse,
        args.seed,
    )
    print(
        f"Validated {len(manifest['rows'])} unique images. Reports: {args.report_dir}"
    )


if __name__ == "__main__":
    main()
