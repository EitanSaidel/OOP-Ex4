# The Amazing Race — Autonomous FPV Mini RC Car

An end-to-end, real-time autonomous driving system for a Wi-Fi FPV mini RC car (I2SE Exercise 4).
The system reads the live FPV camera stream from the car, detects the track centerline in real time,
computes steering and speed commands with no human in the loop, and drives the car around the track
to complete as many laps as possible in 60 seconds without leaving the lane.

## Scope & Core Features

- **Dual-Track Vision (`src/lane_detector.py`)**: Automatically detects whether the track is a dark racing mat with white lines or a white board with black lines, finds the lane centerline, and smooths the trajectory across frames.
- **PID Control + Hardware Driver (`src/controller.py`, `src/rc_driver.py`)**: Converts lane offset and curve slope into `Wheel` (0-100%, 50% straight, >50% right) and `Speed` (0-100%, forward only) commands, then maps them directly to the Tech FPV Car 16-byte UDP protocol (`172.16.11.1:23458`, 20 Hz heartbeat, XOR checksum).
- **Offline Video Overlay & Telemetry (`src/video_overlay.py`)**: Processes any recorded FPV video, draws the yellow centerline and green `Wheel`/`Speed` HUD, and saves both the overlay MP4 and a frame-by-frame CSV (`time,frame,wheel,speed`).
- **Built-in FPV Perspective Simulator (`src/simulator.py`)**: Renders a realistic low-angle FPV view of the closed racing track and runs the exact same vision + PID controller in a 60-second closed loop, counting laps and lane departures.
- **Smartphone Web App (`webapp/server.py`, `webapp/index.html`)**: Simple mobile-friendly web interface (KISS) so any student can start, stop, monitor, or test the car from a phone browser.

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Run Overlay & CSV Generation on an FPV Video
```bash
python3 src/video_overlay.py --input path/to/video.mp4 --output results/overlay.mp4 --csv results/telemetry.csv
```

### 2. Run the 60-Second FPV Autonomous Simulator
```bash
python3 src/simulator.py --duration 60 --output results/sim_race_overlay.mp4 --csv results/sim_race_telemetry.csv
```

### 3. Run the Live Autonomous RC Car (Demo Day)
Connect your laptop to the Tech FPV Car Wi-Fi (`172.16.11.1`), then run:
```bash
python3 src/rc_driver.py --duration 60 --record-dir results/live_run
```

### 4. Launch the Smartphone Web App
```bash
python3 webapp/server.py
```
Open `http://<your-laptop-ip>:5000` on your smartphone browser.

### 5. Run Automated Tests
```bash
python3 -m unittest discover -s tests -v
```
