"""Unit and integration tests for the Autonomous FPV RC Car framework."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from controller import (
    PIDController,
    build_udp_packet,
    STEERING_CENTER,
    STEERING_MIN,
    STEERING_MAX,
    THROTTLE_STOP,
)
from lane_detector import LaneDetector
from simulator import run_simulation


class TestProtocolAndController(unittest.TestCase):
    def test_udp_packet_center_and_stop(self):
        pkt = build_udp_packet(50.0, 0.0)
        self.assertEqual(len(pkt), 16)
        self.assertEqual(pkt[9], STEERING_CENTER)
        self.assertEqual(pkt[10], THROTTLE_STOP)
        self.assertEqual(pkt[14], pkt[9] ^ pkt[10] ^ pkt[11])

    def test_udp_packet_bounds_and_checksum(self):
        left_pkt = build_udp_packet(0.0, 100.0)
        right_pkt = build_udp_packet(100.0, 50.0)
        self.assertEqual(left_pkt[9], STEERING_MIN)
        self.assertEqual(right_pkt[9], STEERING_MAX)
        self.assertEqual(left_pkt[14], left_pkt[9] ^ left_pkt[10] ^ left_pkt[11])
        self.assertEqual(right_pkt[14], right_pkt[9] ^ right_pkt[10] ^ right_pkt[11])

    def test_pid_direction_and_speed_reduction(self):
        pid = PIDController()
        straight = pid.compute(0.0, 0.0)
        self.assertAlmostEqual(straight.wheel_pct, 50.0, delta=1.0)

        pid.reset()
        right_turn = pid.compute(0.5, 0.3)
        self.assertGreater(right_turn.wheel_pct, 55.0)
        self.assertLess(right_turn.speed_pct, straight.speed_pct)


class TestVisionAndSimulator(unittest.TestCase):
    def test_dark_mat_and_white_board_detection(self):
        # Synthetic white-board frame with a black centerline shifted right
        img = np.full((360, 640, 3), 235, dtype=np.uint8)
        img[180:, 400:412] = 20  # centerline right of center (320)
        det = LaneDetector(mode="auto").detect(img)
        self.assertEqual(det.track_mode, "white_board")
        self.assertGreater(det.lateral_error, 0.1)

    def test_simulator_completes_laps_in_lane(self):
        stats = run_simulation(duration_s=30.0, fps=20.0, theme="dark_mat")
        self.assertGreaterEqual(stats["total_laps_exact"], 1.0)
        self.assertGreaterEqual(stats["in_lane_pct"], 95.0)


if __name__ == "__main__":
    unittest.main()
