"""Custom 3D-perspective FPV Mini RC Car Track Simulator.

Constructs a closed racing circuit matching the physical RC track geometry, projects a low-angle
FPV camera view from the car's pose, and runs the exact same LaneDetector + PIDController
closed-loop to benchmark laps per minute and lane-keeping stability.
"""

import argparse
import csv
import math
import os
from typing import Dict, List, Tuple
import cv2
import numpy as np

from lane_detector import LaneDetector
from controller import PIDController
from video_overlay import draw_overlay


def build_track_centerline(num_pts: int = 800) -> np.ndarray:
    """Create a smooth closed racing circuit (in meters) with straights and S-curves."""
    t = np.linspace(0, 2 * math.pi, num_pts, endpoint=False)
    # Peanut/circuit shape ~ 2.4m x 1.6m matching the indoor tabletop racing mat scale
    x = 1.15 * np.cos(t) + 0.16 * np.cos(3 * t)
    y = 0.80 * np.sin(t) + 0.12 * np.sin(2 * t)
    return np.stack([x, y], axis=1)


def build_track_texture(
    centerline: np.ndarray,
    theme: str = "dark_mat",
    ppm: int = 240,
    lane_half_width_m: float = 0.145,
) -> Tuple[np.ndarray, float, float, int]:
    """Render a high-resolution top-down track mat image."""
    margin_m = 0.55
    min_x, min_y = centerline.min(axis=0) - margin_m
    max_x, max_y = centerline.max(axis=0) + margin_m
    img_w = int((max_x - min_x) * ppm)
    img_h = int((max_y - min_y) * ppm)

    if theme == "white_board":
        bg_color = (232, 232, 232)
        road_color = (242, 242, 242)
        edge_color = (25, 25, 25)
        dash_color = (25, 25, 25)
    else:
        bg_color = (80, 96, 78)
        road_color = (62, 54, 48)
        edge_color = (40, 45, 210)
        dash_color = (245, 245, 245)

    canvas = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    def to_px(pt: np.ndarray) -> Tuple[int, int]:
        return (int((pt[0] - min_x) * ppm), int((pt[1] - min_y) * ppm))

    pts_px = np.array([to_px(p) for p in centerline], dtype=np.int32)
    road_w_px = int(lane_half_width_m * 2 * ppm)
    border_w_px = road_w_px + 14

    # Draw outer borders and road surface
    cv2.polylines(canvas, [pts_px], isClosed=True, color=edge_color, thickness=border_w_px, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_px], isClosed=True, color=road_color, thickness=road_w_px, lineType=cv2.LINE_AA)

    # Draw dashed centerline
    dash_len = 8
    gap_len = 8
    n = len(pts_px)
    for i in range(0, n, dash_len + gap_len):
        seg = pts_px[i:min(i + dash_len, n)]
        if len(seg) >= 2:
            cv2.polylines(canvas, [seg], isClosed=False, color=dash_color, thickness=5, lineType=cv2.LINE_AA)

    return canvas, float(min_x), float(min_y), ppm


def render_fpv_frame(
    topdown: np.ndarray,
    min_x: float,
    min_y: float,
    ppm: int,
    car_x: float,
    car_y: float,
    car_theta: float,
    out_w: int = 640,
    out_h: int = 360,
    theme: str = "dark_mat",
) -> np.ndarray:
    """Project the ground-plane track texture into a realistic low-angle FPV camera frame."""
    horizon = int(out_h * 0.44)
    frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # Simple indoor room backdrop above the horizon
    sky_top = (155, 160, 165) if theme == "dark_mat" else (175, 175, 170)
    sky_bot = (110, 115, 120)
    for y in range(horizon):
        t = y / max(1, horizon)
        color = tuple(int(sky_top[c] * (1 - t) + sky_bot[c] * t) for c in range(3))
        frame[y, :] = color

    # Camera parameters (mini RC car roof camera ~6cm high, slight downward pitch)
    cam_h = 0.09
    focal = out_w * 0.46
    ys = np.arange(horizon, out_h, dtype=np.float32)
    xs = np.arange(out_w, dtype=np.float32) - (out_w * 0.5)

    # Ground forward distance z(y) and lateral offset u(x, y)
    dy = np.maximum(ys - (horizon - 18.0), 4.0)
    z = (cam_h * focal) / dy  # meters forward
    z_grid = z[:, None]
    u_grid = (xs[None, :] * z_grid) / focal  # meters right of car

    cos_t = math.cos(car_theta)
    sin_t = math.sin(car_theta)

    # World coordinates on ground plane
    wx = car_x + z_grid * cos_t - u_grid * sin_t
    wy = car_y + z_grid * sin_t + u_grid * cos_t

    map_x = ((wx - min_x) * ppm).astype(np.float32)
    map_y = ((wy - min_y) * ppm).astype(np.float32)

    ground = cv2.remap(
        topdown,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    frame[horizon:, :] = ground
    return frame


def run_simulation(
    duration_s: float = 60.0,
    fps: float = 20.0,
    theme: str = "dark_mat",
    output_video_path: str = "",
    output_csv_path: str = "",
) -> Dict[str, float]:
    """Run closed-loop autonomous racing simulation for duration_s seconds."""
    centerline = build_track_centerline(800)
    lane_half_width = 0.145
    topdown, min_x, min_y, ppm = build_track_texture(centerline, theme=theme, lane_half_width_m=lane_half_width)

    # Compute tangent at start point
    car_x, car_y = float(centerline[0, 0]), float(centerline[0, 1])
    dx0 = centerline[1, 0] - centerline[0, 0]
    dy0 = centerline[1, 1] - centerline[0, 1]
    car_theta = math.atan2(dy0, dx0)

    detector = LaneDetector(mode=theme, smooth_alpha=0.45)
    controller = PIDController(kp=0.68, ki=0.0, kd=0.06, k_curve=0.08, min_speed=45.0, max_speed=86.0)

    dt = 1.0 / fps
    total_frames = int(duration_s * fps)
    wheelbase = 0.085  # 8.5 cm mini RC car wheelbase
    max_speed_mps = 0.72  # realistic indoor mini RC car speed
    max_steer_rad = math.radians(28.0)

    writer = None
    if output_video_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
        writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))

    csv_file = None
    csv_writer = None
    if output_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        csv_file = open(output_csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["time", "frame", "wheel", "speed"])

    laps = 0
    last_idx = 0
    off_track_frames = 0
    lateral_errors_m: List[float] = []
    n_pts = len(centerline)

    for frame_idx in range(total_frames):
        t_sec = frame_idx * dt
        fpv = render_fpv_frame(topdown, min_x, min_y, ppm, car_x, car_y, car_theta, theme=theme)
        det = detector.detect(fpv)
        cmd = controller.compute(det.lateral_error, det.curve_slope, dt=dt, confidence=det.confidence)

        # Bicycle kinematics update
        v_mps = (cmd.speed_pct / 100.0) * max_speed_mps
        steer_norm = (cmd.wheel_pct - 50.0) / 50.0  # -1 left, +1 right
        delta = steer_norm * max_steer_rad
        car_x += v_mps * math.cos(car_theta) * dt
        car_y += v_mps * math.sin(car_theta) * dt
        car_theta += (v_mps / wheelbase) * math.tan(delta) * dt

        # Track progress & lane-keeping check
        dists = np.hypot(centerline[:, 0] - car_x, centerline[:, 1] - car_y)
        nearest_idx = int(np.argmin(dists))
        min_dist_m = float(dists[nearest_idx])
        lateral_errors_m.append(min_dist_m)
        if min_dist_m > lane_half_width:
            off_track_frames += 1

        # Detect lap wrap-around
        if last_idx > int(n_pts * 0.85) and nearest_idx < int(n_pts * 0.15):
            laps += 1
        last_idx = nearest_idx

        if writer is not None:
            overlay = draw_overlay(fpv, det, cmd, extra_status=f"SIM | Laps: {laps} | t={t_sec:.1f}s")
            writer.write(overlay)
        if csv_writer is not None:
            csv_writer.writerow([f"{t_sec:.4f}", frame_idx, f"{cmd.wheel_pct:.1f}", f"{cmd.speed_pct:.1f}"])

    if writer is not None:
        writer.release()
    if csv_file is not None:
        csv_file.close()

    # Add fractional progress of current lap
    total_laps_exact = laps + (last_idx / float(n_pts))
    return {
        "duration_s": duration_s,
        "frames": total_frames,
        "completed_laps": laps,
        "total_laps_exact": round(total_laps_exact, 2),
        "off_track_frames": off_track_frames,
        "in_lane_pct": round(100.0 * (1.0 - off_track_frames / max(1, total_frames)), 2),
        "mean_center_offset_cm": round(float(np.mean(lateral_errors_m)) * 100.0, 2),
        "max_center_offset_cm": round(float(np.max(lateral_errors_m)) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop FPV RC car simulator.")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--theme", default="dark_mat", choices=["dark_mat", "white_board"])
    parser.add_argument("--output", default="results/sim_race_overlay.mp4")
    parser.add_argument("--csv", default="results/sim_race_telemetry.csv")
    args = parser.parse_args()

    stats = run_simulation(args.duration, args.fps, args.theme, args.output, args.csv)
    print("Simulation complete:", stats)


if __name__ == "__main__":
    main()
