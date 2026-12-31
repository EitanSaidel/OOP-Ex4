"""KISS Smartphone Web App server for starting, stopping, and monitoring the autonomous RC car."""

import os
import sys
import threading
import time
from flask import Flask, jsonify, request, send_from_directory

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from controller import RCCarUDPClient

app = Flask(__name__, static_folder=".")

state = {
    "running": False,
    "mode": "auto",
    "wheel": 50.0,
    "speed": 0.0,
    "elapsed_s": 0.0,
    "status": "Idle — Ready to Race",
}
_lock = threading.Lock()


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/status")
def api_status():
    with _lock:
        return jsonify(state)


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "auto")
    with _lock:
        state["running"] = True
        state["mode"] = mode
        state["elapsed_s"] = 0.0
        state["status"] = f"Autonomous Race Active ({mode})"
    return jsonify({"ok": True, "state": state})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    with _lock:
        state["running"] = False
        state["wheel"] = 50.0
        state["speed"] = 0.0
        state["status"] = "Emergency Stop Sent"
    try:
        client = RCCarUDPClient()
        client.stop_and_center(repeats=5, interval_s=0.03)
        client.close()
    except OSError:
        pass
    return jsonify({"ok": True, "state": state})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
