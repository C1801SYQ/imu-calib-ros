#!/usr/bin/env python3
"""Replay a CSV of IMU samples through StaticBiasEstimator.

CSV columns: ax, ay, az, gx, gy, gz. A header row is skipped automatically.
Prints a JSON summary with estimated biases, standard deviations, gravity
magnitude, and whether the gravity check passes within --gravity-tolerance.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imu_calib.calibration import GRAVITY, StaticBiasEstimator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--gravity-tolerance",
        type=float,
        default=0.15,
        help="allowed |gravity_magnitude - 9.80665| in m/s^2",
    )
    return parser.parse_args()


def load_samples(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                values = [float(cell) for cell in row[:6]]
            except ValueError:
                continue  # header line
            if len(values) != 6:
                raise ValueError(f"expected 6 columns, got {len(values)} in {row}")
            rows.append(values)
    return rows


def main() -> int:
    args = parse_args()
    samples = load_samples(args.csv_path)
    if len(samples) < 2:
        print("need at least two samples", file=sys.stderr)
        return 1

    estimator = StaticBiasEstimator(expected_samples=len(samples))
    result = None
    for sample in samples:
        result = estimator.add(*sample)
    if result is None:
        result = estimator.result()

    summary = {
        "sample_count": result.sample_count,
        "accel_bias": list(result.accel_bias),
        "gyro_bias": list(result.gyro_bias),
        "accel_stddev": list(result.accel_stddev),
        "gyro_stddev": list(result.gyro_stddev),
        "gravity_magnitude": result.gravity_magnitude,
        "gravity_expected": GRAVITY,
        "gravity_error": result.gravity_error,
        "gravity_ok": result.gravity_error <= args.gravity_tolerance,
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["gravity_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
