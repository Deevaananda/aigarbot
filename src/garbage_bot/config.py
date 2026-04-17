from __future__ import annotations

from dataclasses import dataclass
import os

from dotenv import load_dotenv


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_int_base0(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value, 0)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    frame_width: int
    frame_height: int
    camera_index: int
    camera_backend: str
    preview: bool
    local_model_path: str
    local_conf_threshold: float
    use_cloud: bool
    cloud_detect_only: bool
    cloud_provider: str
    gemini_api_key: str
    gemini_model: str
    openai_api_key: str
    openai_model: str
    verify_every_sec: float
    fusion_track_threshold: float
    fusion_pick_threshold: float
    pickup_distance_m: float
    max_engage_distance_m: float
    focal_length_px: float
    simulate_actuators: bool
    motor_driver: str
    serial_port: str
    serial_baud: int
    motor_ena_pin: int
    motor_in1_pin: int
    motor_in2_pin: int
    motor_in3_pin: int
    motor_in4_pin: int
    motor_enb_pin: int
    cooldown_sec: float
    arm_enabled: bool
    arm_driver: str
    arm_i2c_address: int
    arm_base_channel: int
    arm_shoulder_channel: int
    arm_elbow_channel: int
    arm_wrist_pitch_channel: int
    arm_wrist_roll_channel: int
    arm_gripper_channel: int
    arm_base_pin: int
    arm_shoulder_pin: int
    arm_elbow_pin: int
    arm_wrist_pitch_pin: int
    arm_wrist_roll_pin: int
    arm_gripper_pin: int


def load_settings() -> Settings:
    load_dotenv(override=False)

    return Settings(
        frame_width=_env_int("FRAME_WIDTH", 320),
        frame_height=_env_int("FRAME_HEIGHT", 240),
        camera_index=_env_int("CAMERA_INDEX", 0),
        camera_backend=os.getenv("CAMERA_BACKEND", "auto").strip().lower(),
        preview=_env_bool("PREVIEW", True),
        local_model_path=os.getenv("LOCAL_MODEL_PATH", "models/detect.tflite"),
        local_conf_threshold=_env_float("LOCAL_CONF_THRESHOLD", 0.35),
        use_cloud=_env_bool("USE_CLOUD", True),
        cloud_detect_only=_env_bool("CLOUD_DETECT_ONLY", True),
        cloud_provider=os.getenv("CLOUD_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip(),
        verify_every_sec=_env_float("VERIFY_EVERY_SEC", 0.8),
        fusion_track_threshold=_env_float("FUSION_TRACK_THRESHOLD", 0.45),
        fusion_pick_threshold=_env_float("FUSION_PICK_THRESHOLD", 0.60),
        pickup_distance_m=_env_float("PICKUP_DISTANCE_M", 0.40),
        max_engage_distance_m=_env_float("MAX_ENGAGE_DISTANCE_M", 1.40),
        focal_length_px=_env_float("FOCAL_LENGTH_PX", 680.0),
        simulate_actuators=_env_bool("SIMULATE_ACTUATORS", True),
        motor_driver=os.getenv("MOTOR_DRIVER", "auto").strip().lower(),
        serial_port=os.getenv("SERIAL_PORT", "/dev/ttyUSB0").strip(),
        serial_baud=_env_int("SERIAL_BAUD", 115200),
        motor_ena_pin=_env_int("MOTOR_ENA_PIN", 12),
        motor_in1_pin=_env_int("MOTOR_IN1_PIN", 5),
        motor_in2_pin=_env_int("MOTOR_IN2_PIN", 6),
        motor_in3_pin=_env_int("MOTOR_IN3_PIN", 20),
        motor_in4_pin=_env_int("MOTOR_IN4_PIN", 21),
        motor_enb_pin=_env_int("MOTOR_ENB_PIN", 13),
        cooldown_sec=_env_float("COOLDOWN_SEC", 4.0),
        arm_enabled=_env_bool("ARM_ENABLED", True),
        arm_driver=os.getenv("ARM_DRIVER", "auto").strip().lower(),
        arm_i2c_address=_env_int_base0("ARM_I2C_ADDRESS", 0x40),
        arm_base_channel=_env_int("ARM_BASE_CHANNEL", 0),
        arm_shoulder_channel=_env_int("ARM_SHOULDER_CHANNEL", 1),
        arm_elbow_channel=_env_int("ARM_ELBOW_CHANNEL", 2),
        arm_wrist_pitch_channel=_env_int("ARM_WRIST_PITCH_CHANNEL", 3),
        arm_wrist_roll_channel=_env_int("ARM_WRIST_ROLL_CHANNEL", 4),
        arm_gripper_channel=_env_int("ARM_GRIPPER_CHANNEL", 5),
        arm_base_pin=_env_int("ARM_BASE_PIN", 17),
        arm_shoulder_pin=_env_int("ARM_SHOULDER_PIN", 18),
        arm_elbow_pin=_env_int("ARM_ELBOW_PIN", 27),
        arm_wrist_pitch_pin=_env_int("ARM_WRIST_PITCH_PIN", 22),
        arm_wrist_roll_pin=_env_int("ARM_WRIST_ROLL_PIN", 23),
        arm_gripper_pin=_env_int("ARM_GRIPPER_PIN", 24),
    )
