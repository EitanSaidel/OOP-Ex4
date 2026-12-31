"""Process an FPV video: draw yellow lane center + green Wheel/Speed HUD and export CSV."""

import argparse
import csv
import os
from typing import Dict
import cv2
import numpy as np

from lane_detector import LaneDetector, LaneDetectionResult
from controller import PIDController, ControlCommand


def draw_overlay(
    frame: np.ndarray,
    det: LaneDetectionResult,
    cmd: ControlCommand,
    extra_status: str = "",
) -> np.ndarray:
    """Draw yellow centerline and green Wheel/Speed overlay matching the assignment spec."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Draw yellow centerline with a subtle dark border for contrast on both dark mats and white boards
    if len(det.center_points) >= 2:
        pts = np.array(det.center_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=False, color=(20, 20, 20), thickness=10, lineType=cv2.LINE_AA)
        cv2.polylines(out, [pts], isClosed=False, color=(0, 245, 255), thickness=6, lineType=cv2.LINE_AA)

    # Mark lookahead target dot
    cv2.circle(out, (int(det.lookahead_x), int(det.lookahead_y)), 6, (0, 200, 0), -1, cv2.LINE_AA)

    # Green Wheel and Speed labels on the right side (matching the assignment example image)
    text_x = int(w * 0.56)
    text_y = int(h * 0.68)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.65, w / 900.0)
    wheel_text = f"Wheel: {int(round(cmd.wheel_pct))}%"
    speed_text = f"Speed: {int(round(cmd.speed_pct))}%"

    for idx, line in enumerate((wheel_text, speed_text)):
        y = text_y + idx * int(34 * scale)
        cv2.putText(out, line, (text_x + 2, y + 2), font, scale, (15, 15, 15), 4, cv2.LINE_AA)
        cv2.putText(out, line, (text_x, y), font, scale, (40, 235, 40), 2, cv2.LINE_AA)

    # Compact steering gauge at top-left
    bar_x, bar_y, bar_w, bar_h = 18, 18, 180, 14
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (30, 30, 30), -1)
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.line(out, (bar_x + bar_w // 2, bar_y), (bar_x + bar_w // 2, bar_y + bar_h), (180, 180, 180), 1)
    knob_x = int(bar_x + (cmd.wheel_pct / 100.0) * bar_w)
    cv2.circle(out, (knob_x, bar_y + bar_h // 2), 7, (0, 245, 255), -1, cv2.LINE_AA)

    status_label = f"Mode: {det.track_mode} | Conf: {det.confidence:.0%}"
    if extra_status:
        status_label = f"{status_label} | {extra_status}"
    cv2.putText(out, status_label, (19, 52), font, 0.5, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(out, status_label, (18, 51), font, 0.5, (240, 240, 240), 1, cv2.LINE_AA)

    return out


def process_video(
    input_path: str,
    output_video_path: str,
    output_csv_path: str,
    mode: str = "auto",
) -> Dict[str, float]:
    """Run lane detection + PID control on an FPV video and write overlay MP4 + CSV."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

    detector = LaneDetector(mode=mode)
    controller = PIDController()

    frame_idx = 0
    wheel_vals = []
    speed_vals = []
    conf_vals = []

    with open(output_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["time", "frame", "wheel", "speed"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = frame_idx / fps
            det = detector.detect(frame)
            cmd = controller.compute(det.lateral_error, det.curve_slope, dt=1.0 / fps, confidence=det.confidence)
            overlay = draw_overlay(frame, det, cmd)
            writer.write(overlay)

            csv_writer.writerow([f"{t_sec:.4f}", frame_idx, f"{cmd.wheel_pct:.1f}", f"{cmd.speed_pct:.1f}"])
            wheel_vals.append(cmd.wheel_pct)
            speed_vals.append(cmd.speed_pct)
            conf_vals.append(det.confidence)
            frame_idx += 1

    cap.release()
    writer.release()

    return {
        "frames": frame_idx,
        "fps": round(fps, 2),
        "duration_s": round(frame_idx / fps, 2),
        "avg_wheel_pct": round(float(np.mean(wheel_vals)) if wheel_vals else 50.0, 2),
        "avg_speed_pct": round(float(np.mean(speed_vals)) if speed_vals else 0.0, 2),
        "avg_confidence": round(float(np.mean(conf_vals)) if conf_vals else 0.0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlay lane centerline and Wheel/Speed controls on an FPV video.")
    parser.add_argument("--input", required=True, help="Path to input FPV MP4 video")
    parser.add_argument("--output", required=True, help="Path to output overlay MP4 video")
    parser.add_argument("--csv", required=True, help="Path to output CSV file (time,frame,wheel,speed)")
    parser.add_argument("--mode", default="auto", choices=["auto", "dark_mat", "white_board"])
    args = parser.parse_args()

    stats = process_video(args.input, args.output, args.csv, mode=args.mode)
    print("Overlay processing complete:", stats)


if __name__ == "__main__":
    main()
