"""Unit tests for stationary IMU bias estimation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imu_calib.calibration import GRAVITY, StaticBiasEstimator  # noqa: E402


class StaticBiasEstimatorTest(unittest.TestCase):
    def test_requires_at_least_two_samples(self):
        with self.assertRaises(ValueError):
            StaticBiasEstimator(expected_samples=1)
        estimator = StaticBiasEstimator()
        estimator.add(0.0, 0.0, GRAVITY, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            estimator.result()

    def test_completes_after_expected_samples(self):
        estimator = StaticBiasEstimator(expected_samples=3)
        self.assertIsNone(estimator.add(0.05, -0.01, GRAVITY, 0.002, 0.001, -0.003))
        self.assertIsNone(estimator.add(0.05, -0.01, GRAVITY, 0.002, 0.001, -0.003))
        result = estimator.add(0.05, -0.01, GRAVITY, 0.002, 0.001, -0.003)

        self.assertIsNotNone(result)
        self.assertTrue(estimator.is_complete)
        self.assertEqual(result.sample_count, 3)
        self.assertAlmostEqual(result.accel_bias[0], 0.05)
        self.assertAlmostEqual(result.accel_bias[1], -0.01)
        self.assertAlmostEqual(result.gyro_bias[2], -0.003)
        self.assertAlmostEqual(result.gravity_magnitude, GRAVITY, places=3)

    def test_apply_subtracts_bias(self):
        estimator = StaticBiasEstimator(expected_samples=2)
        sample = (0.2, -0.4, GRAVITY, 0.01, -0.02, 0.03)
        estimator.add(*sample)
        result = estimator.add(*sample)

        accel, gyro = estimator.apply(result, (1.2, 0.6, GRAVITY + 0.4), (0.11, 0.0, 0.03))
        self.assertAlmostEqual(accel[0], 1.0)
        self.assertAlmostEqual(accel[1], 1.0)
        self.assertAlmostEqual(accel[2], 0.4)
        self.assertAlmostEqual(gyro[0], 0.10)
        self.assertAlmostEqual(gyro[2], 0.0)

    def test_reset_clears_samples_and_result(self):
        estimator = StaticBiasEstimator(expected_samples=2)
        estimator.add(0.0, 0.0, GRAVITY, 0.0, 0.0, 0.0)
        estimator.add(0.0, 0.0, GRAVITY, 0.0, 0.0, 0.0)
        self.assertTrue(estimator.is_complete)

        estimator.reset()
        self.assertFalse(estimator.is_complete)
        self.assertEqual(estimator.sample_count, 0)

    def test_stddev_reports_zero_for_constant_signal(self):
        estimator = StaticBiasEstimator(expected_samples=2)
        estimator.add(0.0, 0.0, GRAVITY, 0.0, 0.0, 0.0)
        result = estimator.add(0.0, 0.0, GRAVITY, 0.0, 0.0, 0.0)
        self.assertEqual(result.accel_stddev, (0.0, 0.0, 0.0))
        self.assertEqual(result.gyro_stddev, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
