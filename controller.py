"""PID steering + curvature-adaptive speed controller and Tech FPV Car UDP protocol."""

from dataclasses import dataclass
import socket
import time

# Verified Tech FPV Car protocol constants (from naomital/my-car-control)
CAR_IP = "172.16.11.1"
CONTROL_PORT = 23458
RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"

BASE_PACKET = bytes.fromhex("ca47d500000000006680808000008099")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14

STEERING_MIN = 0x40   # 64  (full left)
STEERING_CENTER = 0x80  # 128 (straight)
STEERING_MAX = 0xC0   # 192 (full right)

THROTTLE_STOP = 0x80  # 128 (stop)
THROTTLE_MIN_FWD = 0x88  # 136 (minimum moving forward)
THROTTLE_MAX_FWD = 0xA0  # 160 (fast forward, safe indoor limit)


@dataclass
class ControlCommand:
    """Normalized wheel and speed percentages (0-100%, no reverse needed)."""
    wheel_pct: float  # 0 = full left, 50 = straight, 100 = full right
    speed_pct: float  # 0 = stop, 100 = max forward


class PIDController:
    """Real-time steering & speed controller for autonomous lane keeping."""

    def __init__(
        self,
        kp: float = 0.72,
        ki: float = 0.02,
        kd: float = 0.14,
        k_curve: float = 0.28,
        min_speed: float = 35.0,
        max_speed: float = 78.0,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.k_curve = k_curve
        self.min_speed = min_speed
        self.max_speed = max_speed
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_wheel = 50.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_wheel = 50.0

    def compute(
        self,
        lateral_error: float,
        curve_slope: float,
        dt: float = 1.0 / 25.0,
        confidence: float = 1.0,
    ) -> ControlCommand:
        dt = max(1e-3, min(dt, 0.2))
        self._integral = max(-0.5, min(0.5, self._integral + lateral_error * dt))
        derivative = (lateral_error - self._prev_error) / dt
        self._prev_error = lateral_error

        raw_steer = (
            self.kp * lateral_error
            + self.ki * self._integral
            + self.kd * derivative
            + self.k_curve * curve_slope
        )
        raw_steer = max(-1.0, min(1.0, raw_steer))
        target_wheel = 50.0 + raw_steer * 50.0

        # Smooth steering transitions slightly to avoid jittery servo oscillations
        wheel_pct = 0.70 * target_wheel + 0.30 * self._prev_wheel
        wheel_pct = max(0.0, min(100.0, wheel_pct))
        self._prev_wheel = wheel_pct

        turn_severity = abs(wheel_pct - 50.0) / 50.0
        speed_pct = self.max_speed - (self.max_speed - self.min_speed) * (turn_severity ** 1.15)
        if confidence < 0.25:
            speed_pct = min(speed_pct, self.min_speed)
        speed_pct = max(0.0, min(100.0, speed_pct))

        return ControlCommand(wheel_pct=round(wheel_pct, 1), speed_pct=round(speed_pct, 1))


def build_udp_packet(wheel_pct: float, speed_pct: float) -> bytes:
    """Build a valid 16-byte Tech FPV Car UDP control packet with XOR checksum."""
    wheel_clamped = max(0.0, min(100.0, wheel_pct))
    speed_clamped = max(0.0, min(100.0, speed_pct))

    steering_byte = int(round(STEERING_MIN + (wheel_clamped / 100.0) * (STEERING_MAX - STEERING_MIN)))
    if speed_clamped <= 1.0:
        throttle_byte = THROTTLE_STOP
    else:
        throttle_byte = int(round(
            THROTTLE_MIN_FWD + (speed_clamped / 100.0) * (THROTTLE_MAX_FWD - THROTTLE_MIN_FWD)
        ))

    packet = bytearray(BASE_PACKET)
    packet[STEERING_BYTE_OFFSET] = steering_byte & 0xFF
    packet[THROTTLE_BYTE_OFFSET] = throttle_byte & 0xFF
    packet[CHECKSUM_BYTE_OFFSET] = packet[9] ^ packet[10] ^ packet[11]
    return bytes(packet)


class RCCarUDPClient:
    """Fire-and-forget 20 Hz UDP controller with safe shutdown."""

    def __init__(self, car_ip: str = CAR_IP, port: int = CONTROL_PORT):
        self.car_ip = car_ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, wheel_pct: float, speed_pct: float) -> bytes:
        pkt = build_udp_packet(wheel_pct, speed_pct)
        self.sock.sendto(pkt, (self.car_ip, self.port))
        return pkt

    def stop_and_center(self, repeats: int = 10, interval_s: float = 0.05) -> None:
        pkt = build_udp_packet(50.0, 0.0)
        for _ in range(repeats):
            self.sock.sendto(pkt, (self.car_ip, self.port))
            time.sleep(interval_s)

    def close(self) -> None:
        self.sock.close()
