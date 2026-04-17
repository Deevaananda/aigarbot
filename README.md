# AI Garbage Pickup Robot (Raspberry Pi 3B+ + Raspi Cam)

This project is a starter kit for a road-cleaning robot that:

1. Detects likely trash (bottles/cans) locally on Raspberry Pi.
2. Uses Gemini or ChatGPT Vision API to verify uncertain detections.
3. Fuses local + cloud confidence to decide whether to approach and pick up.

It is designed for Raspberry Pi 3B+ with a Raspberry Pi camera, where local compute is limited.

## Hybrid Method (Why It Works on Pi 3B+)

- Local detector (fast, cheap):
  - TFLite SSD model for bottle/cup-like objects.
  - Fallback contour-based can heuristic.
- Cloud verifier (accurate, slower):
  - Sends only cropped candidate image to Gemini or ChatGPT API.
  - Returns JSON with class + confidence.
- Fusion logic:
  - Uses distance, local confidence, cloud confidence.
  - Picks up only when score is high enough and target is within pickup range.

This reduces false positives while keeping latency manageable.

## Folder Structure

- `run_robot.py` - entry point.
- `src/garbage_bot/` - robot modules.
- `scripts/download_tflite_model.py` - downloads local detection model.
- `.env.example` - runtime configuration template.

## Hardware Notes

You still need your own motor driver and arm/gripper hardware wiring.

`RobotController` currently speaks simple serial commands (or simulation mode). Replace with direct GPIO control if needed.

If you are using a non-official camera (USB webcam, CSI clone, etc.), use OpenCV backend by setting:

- `CAMERA_BACKEND=opencv` or `CAMERA_BACKEND=opencv_v4l2`
- `CAMERA_INDEX=0` (or try 1, 2)

## 1) Raspberry Pi Setup

On Raspberry Pi OS (Bullseye/Bookworm):

```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv libopenblas-dev
```

Install `python3-picamera2` only if you want to use the official Raspberry Pi camera stack:

```bash
sudo apt install -y python3-picamera2
```

If your image still has it, `libatlas-base-dev` is optional. Some Bookworm images no longer provide it.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install Python packages:

```bash
pip install -r requirements.txt
sudo apt install -y python3-tflite-runtime || pip install tflite-runtime
```

If `tflite-runtime` is unavailable on your OS/Python combination, you can still run this project.
It will use OpenCV DNN + contour fallback instead of TFLite.

## 2) Configure Environment

Copy env template:

```bash
cp .env.example .env
```

Edit `.env` and set at least one API key:

- `GEMINI_API_KEY=...` or
- `OPENAI_API_KEY=...`

Set provider:

- `CLOUD_PROVIDER=gemini` or
- `CLOUD_PROVIDER=openai`

For non-official camera users, also set:

- `CAMERA_BACKEND=opencv`
- `CAMERA_INDEX=0`

## 3) Download Local TFLite Model

```bash
python scripts/download_tflite_model.py
```

It saves model to `models/detect.tflite`.

If TFLite is not installable, download OpenCV fallback model instead:

```bash
python scripts/download_opencv_ssd_model.py
```

It saves:

- `models/MobileNetSSD_deploy.prototxt`
- `models/MobileNetSSD_deploy.caffemodel`

## 4) Run

```bash
python run_robot.py
```

Press `q` in preview window to quit.

For headless robot mode:

- set `PREVIEW=false` in `.env`.

## Tuning Tips (Important)

- For better FPS on Pi 3B+, use:
  - `FRAME_WIDTH=320`
  - `FRAME_HEIGHT=240`
- Adjust confidence thresholds:
  - `LOCAL_CONF_THRESHOLD`
  - `FUSION_TRACK_THRESHOLD`
  - `FUSION_PICK_THRESHOLD`
- Calibrate distance:
  - `FOCAL_LENGTH_PX`
  - `PICKUP_DISTANCE_M`

## Safety

- Test motion with wheels lifted first.
- Keep manual emergency stop switch in hardware.
- Add obstacle sensing (ultrasonic/LiDAR) before autonomous road use.

## Next Upgrades

- Add a tiny segmentation model for more precise can detection.
- Add tracker (SORT/ByteTrack) so cloud verification is not repeated every frame.
- Log images + decisions for retraining.
