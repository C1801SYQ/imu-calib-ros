"""Stationary IMU bias estimation and gravity validation."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import List, Sequence, Tuple

GRAVITY = 9.80665


@dataclass(frozen=True)
class CalibrationResult:
    """Bias and noise statistics estimated from stationary samples."""

    accel_bias: Tuple[float, float, float]
    gyro_bias: Tuple[float, float, float]
    accel_stddev: Tuple[float, float, float]
    gyro_stddev: Tuple[float, float, float]
    gravity_magnitude: float
    sample_count: int

    @property
    def gravity_error(self) -> float:
        return abs(self.gravity_magnitude - GRAVITY)


def _mean(vectors: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    n = len(vectors)
    return tuple(sum(v[i] for v in vectors) / n for i in range(3))


def _stddev(
    vectors: Sequence[Sequence[float]], mean: Sequence[float]
) -> Tuple[float, float, float]:
    n = len(vectors)
    if n < 2:
        return (0.0, 0.0, 0.0)
    var = [sum((v[i] - mean[i]) ** 2 for v in vectors) / (n - 1) for i in range(3)]
    return tuple(sqrt(value) for value in var)


class StaticBiasEstimator:
    """Accumulates resting IMU samples and estimates constant biases."""

    def __init__(self, expected_samples: int = 400) -> None:
        if expected_samples < 2:
            raise ValueError("expected_samples must be at least 2")
        self.expected_samples = expected_samples
        self._accel: List[Tuple[float, float, float]] = []
        self._gyro: List[Tuple[float, float, float]] = []
        self._result: CalibrationResult | None = None

    def reset(self) -> None:
        self._accel.clear()
        self._gyro.clear()
        self._result = None

    @property
    def sample_count(self) -> int:
        return len(self._accel)

    @property
    def is_complete(self) -> bool:
        return self._result is not None

    def add(
        self,
        accel_x: float,
        accel_y: float,
        accel_z: float,
        gyro_x: float,
        gyro_y: float,
        gyro_z: float,
    ) -> CalibrationResult | None:
        """Add one sample; returns the result once enough samples exist."""
        if self._result is not None:
            return self._result
        self._accel.append((accel_x, accel_y, accel_z))
        self._gyro.append((gyro_x, gyro_y, gyro_z))
        if len(self._accel) >= self.expected_samples:
            self._result = self.result()
        return self._result

    def result(self) -> CalibrationResult:
        """Compute the result from samples collected so far."""
        if self._result is not None:
            return self._result
        if len(self._accel) < 2:
            raise ValueError("need at least two samples to calibrate")
        accel_bias = _mean(self._accel)
        gyro_bias = _mean(self._gyro)
        magnitude = sqrt(sum(component * component for component in accel_bias))
        return CalibrationResult(
            accel_bias=tuple(float(x) for x in accel_bias),
            gyro_bias=tuple(float(x) for x in gyro_bias),
            accel_stddev=_stddev(self._accel, accel_bias),
            gyro_stddev=_stddev(self._gyro, gyro_bias),
            gravity_magnitude=magnitude,
            sample_count=len(self._accel),
        )

    @staticmethod
    def apply(
        result: CalibrationResult,
        accel: Sequence[float],
        gyro: Sequence[float],
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Subtract estimated biases from one accelerometer/gyro reading."""
        corrected_accel = tuple(
            float(accel[i] - result.accel_bias[i]) for i in range(3)
        )
        corrected_gyro = tuple(
            float(gyro[i] - result.gyro_bias[i]) for i in range(3)
        )
        return corrected_accel, corrected_gyro
