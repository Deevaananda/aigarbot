from __future__ import annotations

import atexit
import logging
import os
from typing import Dict

from flask import Flask, jsonify, request

from .config import load_settings
from .robot_controller import RobotController


LOGGER = logging.getLogger(__name__)


def _mobile_page() -> str:
    return """<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Robot Remote</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --accent:#22c55e; --text:#e2e8f0; }
    body { margin:0; font-family: system-ui, sans-serif; background:linear-gradient(135deg,#020617,#0f172a); color:var(--text); }
    .wrap { max-width:760px; margin:0 auto; padding:16px; }
    .card { background:var(--card); border-radius:14px; padding:14px; margin-bottom:14px; }
    h2 { margin:0 0 10px; font-size:1.05rem; }
    .grid { display:grid; gap:10px; }
    .drive { grid-template-columns:1fr 1fr 1fr; align-items:center; }
    button { border:0; border-radius:12px; padding:12px; font-weight:700; font-size:1rem; background:#334155; color:var(--text); }
    button:active { transform:scale(0.98); }
    .go { background:var(--accent); color:#052e16; }
    .danger { background:#ef4444; color:#fff; }
    .row { display:grid; grid-template-columns:130px 1fr 58px; gap:10px; align-items:center; margin-bottom:10px; }
    input[type=range] { width:100%; }
    .small { font-size:0.86rem; opacity:0.9; }
  </style>
</head>
<body>
  <div class=\"wrap\"> 
    <div class=\"card\">
      <h2>Drive</h2>
      <div class=\"small\">Hold button to move. Release to stop.</div>
      <div style=\"margin:10px 0;\">Speed: <span id=\"spdval\">0.25</span></div>
      <input id=\"speed\" type=\"range\" min=\"0.08\" max=\"0.8\" step=\"0.01\" value=\"0.25\" />
      <div class=\"grid drive\" style=\"margin-top:12px;\"> 
        <div></div>
        <button class=\"go\" data-drive=\"forward\">Forward</button>
        <div></div>
        <button class=\"go\" data-drive=\"left\">Left</button>
        <button class=\"danger\" id=\"stop\">Stop</button>
        <button class=\"go\" data-drive=\"right\">Right</button>
        <div></div>
        <button class=\"go\" data-drive=\"backward\">Backward</button>
        <div></div>
      </div>
    </div>

    <div class=\"card\">
      <h2>Arm (6 Servos)</h2>
      <div id=\"arm\"></div>
      <div style=\"display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:8px;\">
        <button onclick=\"armHome()\">Home</button>
        <button onclick=\"gripOpen()\">Grip Open</button>
        <button onclick=\"gripClose()\">Grip Close</button>
      </div>
    </div>
  </div>

<script>
const joints = ["base","shoulder","elbow","wrist_pitch","wrist_roll","gripper"];
const armDiv = document.getElementById("arm");
const speedEl = document.getElementById("speed");
const speedVal = document.getElementById("spdval");
speedEl.addEventListener("input", () => speedVal.textContent = Number(speedEl.value).toFixed(2));

function post(url, data={}) {
  return fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
}

function mkRow(j, val=90) {
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<div>${j}</div><input type=\"range\" min=\"0\" max=\"180\" step=\"1\" value=\"${Math.round(val)}\" id=\"${j}\" /><div id=\"${j}_v\">${Math.round(val)}</div>`;
  const slider = row.querySelector("input");
  const out = row.querySelector(`#${j}_v`);
  slider.addEventListener("input", async () => {
    out.textContent = slider.value;
    await post("/api/arm/set", {joint:j, angle:Number(slider.value)});
  });
  armDiv.appendChild(row);
}

async function loadArm() {
  const res = await fetch("/api/state");
  const data = await res.json();
  armDiv.innerHTML = "";
  joints.forEach((j) => mkRow(j, data.arm_pose && data.arm_pose[j] !== undefined ? data.arm_pose[j] : 90));
}

function startDrive(action) {
  post("/api/drive", {action, speed:Number(speedEl.value)});
}
function stopDrive() {
  post("/api/drive", {action:"stop"});
}

document.querySelectorAll("[data-drive]").forEach((btn) => {
  const a = btn.getAttribute("data-drive");
  ["mousedown","touchstart"].forEach(evt => btn.addEventListener(evt, (e) => { e.preventDefault(); startDrive(a); }));
  ["mouseup","mouseleave","touchend","touchcancel"].forEach(evt => btn.addEventListener(evt, (e) => { e.preventDefault(); stopDrive(); }));
});

document.getElementById("stop").addEventListener("click", stopDrive);

async function armHome(){ await post("/api/arm/home"); await loadArm(); }
async function gripOpen(){ await post("/api/arm/set", {joint:"gripper", angle:62}); await loadArm(); }
async function gripClose(){ await post("/api/arm/set", {joint:"gripper", angle:22}); await loadArm(); }

loadArm();
</script>
</body>
</html>
"""


def run_manual_remote() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    settings = load_settings()
    app = Flask(__name__)
    robot = RobotController(
        simulate=settings.simulate_actuators,
        serial_port=settings.serial_port,
        serial_baud=settings.serial_baud,
      motor_driver=settings.motor_driver,
      motor_pins=(
        settings.motor_ena_pin,
        settings.motor_in1_pin,
        settings.motor_in2_pin,
        settings.motor_in3_pin,
        settings.motor_in4_pin,
        settings.motor_enb_pin,
      ),
        arm_enabled=settings.arm_enabled,
        arm_driver=settings.arm_driver,
        arm_i2c_address=settings.arm_i2c_address,
        arm_channels=(
            settings.arm_base_channel,
            settings.arm_shoulder_channel,
            settings.arm_elbow_channel,
            settings.arm_wrist_pitch_channel,
            settings.arm_wrist_roll_channel,
            settings.arm_gripper_channel,
        ),
          arm_pins=(
            settings.arm_base_pin,
            settings.arm_shoulder_pin,
            settings.arm_elbow_pin,
            settings.arm_wrist_pitch_pin,
            settings.arm_wrist_roll_pin,
            settings.arm_gripper_pin,
          ),
    )

    @atexit.register
    def _cleanup() -> None:
        try:
            robot.stop()
            robot.close()
        except Exception:
            pass

    @app.get("/")
    def index():
        return _mobile_page()

    @app.get("/api/state")
    def state():
        return jsonify({"simulate": robot.simulate, "arm_pose": robot.arm_pose()})

    @app.post("/api/drive")
    def drive():
        body: Dict[str, object] = request.get_json(silent=True) or {}
        action = str(body.get("action", "stop"))
        speed = float(body.get("speed", 0.20))
        try:
            robot.drive(action, speed=speed)
            return jsonify({"ok": True})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/arm/set")
    def arm_set():
        body: Dict[str, object] = request.get_json(silent=True) or {}
        joint = str(body.get("joint", ""))
        angle = float(body.get("angle", 90.0))
        try:
            robot.arm_set(joint, angle)
            return jsonify({"ok": True, "arm_pose": robot.arm_pose()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/arm/nudge")
    def arm_nudge():
        body: Dict[str, object] = request.get_json(silent=True) or {}
        joint = str(body.get("joint", ""))
        delta = float(body.get("delta", 0.0))
        try:
            robot.arm_nudge(joint, delta)
            return jsonify({"ok": True, "arm_pose": robot.arm_pose()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/arm/home")
    def arm_home():
        try:
            robot.arm_home()
            return jsonify({"ok": True, "arm_pose": robot.arm_pose()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/stop")
    def stop():
        robot.stop()
        return jsonify({"ok": True})

    host = os.getenv("REMOTE_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.getenv("REMOTE_PORT", "8080"))
    LOGGER.info("Manual remote ready at http://%s:%s", host, port)
    app.run(host=host, port=port, debug=False)
