"""Live autonomous RC car driver (no human in the loop).

Reads RTSP video from the Tech FPV Car (rtsp://172.16.11.1/live/ch00_1), runs LaneDetector
and PIDController in real time, transmits 20 Hz UDP packets to 172.16.11.1:23458, and records
original video, overlay video, and CSV telemetry.
"""

import argparse
import csv
import os
import time
import cv2

from lane_detector import LaneDetector
from controller import PIDController, RCCarUDPClient, CAR_IP, CONTROL_PORT, RTSP_URL
from video_overlay import draw_overlay


def run_autonomous_race(
    duration_s: float = 60.0,
    mode: str = "auto",
    record_dir: str = "results/live_run",
    rtsp_url: str = RTSP_URL,
    car_ip: str = CAR_IP,
    port: int = CONTROL_PORT,
    dry_run: bool = False,
) -> None:
    os.makedirs(record_dir, exist_ok=True)
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not connect to FPV camera at {rtsp_url}. Check Wi-Fi connection.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or fps > 60:
        fps = 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(os.path.join(record_dir, "original.mp4"), fourcc, fps, (w, h))
    ov_writer = cv2.VideoWriter(os.path.join(record_dir, "overlay.mp4"), fourcc, fps, (w, h))
    csv_file = open(os.path.join(record_dir, "telemetry.csv"), "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["time", "frame", "wheel", "speed"])

    detector = LaneDetector(mode=mode)
    controller = PIDController()
    udp = None if dry_run else RCCarUDPClient(car_ip=car_ip, port=port)

    start_time = time.time()
    last_send = 0.0
    frame_idx = 0

    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed >= duration_s:
                break

            ret, frame = cap.read()
            if not ret:
                continue

            det = detector.detect(frame)
            cmd = controller.compute(det.lateral_error, det.curve_slope, dt=1.0 / fps, confidence=det.confidence)

            now = time.time()
            if udp is not None and (now - last_send) >= 0.05:
                udp.send(cmd.wheel_pct, cmd.speed_pct)
                last_send = now

            overlay = draw_overlay(frame, det, cmd, extra_status=f"LIVE | {elapsed:.1f}s/{duration_s:.0f}s")
            raw_writer.write(frame)
            ov_writer.write(overlay)
            csv_writer.writerow([f"{elapsed:.4f}", frame_idx, f"{cmd.wheel_pct:.1f}", f"{cmd.speed_pct:.1f}"])
            frame_idx += 1

            cv2.imshow("Amazing Race — Autonomous FPV", overlay)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27, ord("x")):
                break
    finally:
        if udp is not None:
            udp.stop_and_center()
            udp.close()
        cap.release()
        raw_writer.release()
        ov_writer.release()
        csv_file.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous 1-minute RC car race controller.")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--mode", default="auto", choices=["auto", "dark_mat", "white_board"])
    parser.add_argument("--record-dir", default="results/live_run")
    parser.add_argument("--dry-run", action="store_true", help="Do not transmit UDP packets")
    args = parser.parse_args()
    run_autonomous_race(args.duration, args.mode, args.record_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
