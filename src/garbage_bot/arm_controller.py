from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import time
from typing import Dict, Optional


LOGGER = logging.getLogger(__name__)

try:
    from adafruit_servokit import ServoKit  # type: ignore
except Exception:
    ServoKit = None

try:
    import pigpio  # type: ignore
except Exception:
    pigpio = None

try:
    import RPi.GPIO as GPIO  # type: ignore
except Exception:
    GPIO = None


@dataclass(frozen=True)
class ArmPose:
    base: float
    shoulder: float
    elbow: float
    wrist_pitch: float
    wrist_roll: float
    gripper: float


class SixServoArmController:
    """
    Controller for a 5-DOF arm + gripper (6 servos total).

    Joint order:
    1) base rotation
    2) shoulder
    3) elbow
    4) wrist pitch
    5) wrist roll
    6) gripper
    """

    JOINTS = ("base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper")
    DEFAULT_CHANNEL_MAP = {
        "base": 0,
        "shoulder": 1,
        "elbow": 2,
        "wrist_pitch": 3,
        "wrist_roll": 4,
        "gripper": 5,
    }
    DEFAULT_PIN_MAP = {
        "base": 17,
        "shoulder": 18,
        "elbow": 27,
        "wrist_pitch": 22,
        "wrist_roll": 23,
        "gripper": 24,
    }

    # These angles are safe starter values for typical 5-DOF educational arms.
    # Tune these constants for your link lengths and servo horn orientation.
    HOME_POSE = ArmPose(base=90, shoulder=110, elbow=80, wrist_pitch=95, wrist_roll=90, gripper=62)
    PRE_GRAB_POSE = ArmPose(base=90, shoulder=88, elbow=112, wrist_pitch=122, wrist_roll=90, gripper=62)
    GRAB_POSE = ArmPose(base=90, shoulder=82, elbow=128, wrist_pitch=132, wrist_roll=90, gripper=62)
    LIFT_POSE = ArmPose(base=90, shoulder=102, elbow=92, wrist_pitch=102, wrist_roll=90, gripper=22)
    DROP_POSE = ArmPose(base=24, shoulder=96, elbow=90, wrist_pitch=104, wrist_roll=90, gripper=22)

    def __init__(
        self,
        simulate: bool,
        driver: str = "auto",
        i2c_address: int = 0x40,
        channel_map: Optional[Dict[str, int]] = None,
        pin_map: Optional[Dict[str, int]] = None,
    ) -> None:
        self.simulate = simulate
        self.driver = driver.strip().lower()
        self.channel_map = dict(self.DEFAULT_CHANNEL_MAP)
        if channel_map:
            self.channel_map.update(channel_map)
        self.pin_map = dict(self.DEFAULT_PIN_MAP)
        if pin_map:
            self.pin_map.update(pin_map)

        self._kit = None
        self._pi = None
        self._gpio_pwm: Dict[str, object] = {}
        self._backend = "sim"
        self._current_pose = self.HOME_POSE

        if not self.simulate:
            self._init_servo_backend(i2c_address)

        self.move_to_pose(self.HOME_POSE, duration_s=0.35, steps=12)

    def _init_servo_backend(self, i2c_address: int) -> None:
        if self.driver == "sim":
            self.simulate = True
            self._backend = "sim"
            LOGGER.info("Arm driver set to simulation mode.")
            return

        if self.driver in {"direct", "direct_pigpio", "pigpio"}:
            self._init_pigpio_backend()
            return

        if self.driver in {"direct_gpio", "gpio", "rpi_gpio"}:
            self._init_rpi_gpio_backend()
            return

        if self.driver not in {"auto", "servokit"}:
            LOGGER.warning("Unknown ARM_DRIVER=%s. Falling back to simulation.", self.driver)
            self.simulate = True
            self._backend = "sim"
            return

        if self.driver == "auto":
            # Prefer daemon-free RPi GPIO first; fallback to pigpio, then ServoKit.
            self._init_rpi_gpio_backend()
            if not self.simulate and self._backend == "rpi_gpio":
                return
            self._init_pigpio_backend()
            if not self.simulate and self._backend == "pigpio":
                return

        if ServoKit is None:
            LOGGER.warning(
                "adafruit-circuitpython-servokit is not installed; arm will run in simulation mode."
            )
            self.simulate = True
            self._backend = "sim"
            return

        try:
            try:
                self._kit = ServoKit(channels=16, address=i2c_address)
            except TypeError:
                # Older ServoKit releases may not expose address argument.
                self._kit = ServoKit(channels=16)

            for joint in self.JOINTS:
                channel = self.channel_map[joint]
                self._kit.servo[channel].set_pulse_width_range(500, 2500)

            self._backend = "servokit"
            LOGGER.info("Arm controller initialized via ServoKit at I2C address 0x%X.", i2c_address)
        except Exception as exc:
            LOGGER.warning("Failed to initialize ServoKit (%s). Falling back to simulation.", exc)
            self._kit = None
            self.simulate = True
            self._backend = "sim"

    def _init_pigpio_backend(self) -> None:
        if pigpio is None:
            LOGGER.warning("pigpio Python package missing; falling back to simulation mode.")
            self.simulate = True
            self._backend = "sim"
            return

        try:
            pi = pigpio.pi()
            if not pi.connected:
                raise RuntimeError("Cannot connect to pigpio daemon. Start with: sudo systemctl start pigpiod")

            for joint in self.JOINTS:
                pin = int(self.pin_map[joint])
                pi.set_mode(pin, pigpio.OUTPUT)
                pi.set_PWM_frequency(pin, 50)

            self._pi = pi
            self._backend = "pigpio"
            LOGGER.info("Arm controller initialized via direct GPIO pigpio.")
        except Exception as exc:
            LOGGER.warning("Failed to initialize pigpio backend (%s). Falling back to simulation.", exc)
            self._pi = None
            self.simulate = True
            self._backend = "sim"

    def _init_rpi_gpio_backend(self) -> None:
        if GPIO is None:
            LOGGER.warning("RPi.GPIO package missing; direct GPIO backend unavailable.")
            self.simulate = True
            self._backend = "sim"
            return

        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            self._gpio_pwm = {}
            for joint in self.JOINTS:
                pin = int(self.pin_map[joint])
                GPIO.setup(pin, GPIO.OUT)
                pwm = GPIO.PWM(pin, 50)
                pwm.start(0.0)
                self._gpio_pwm[joint] = pwm
            self._backend = "rpi_gpio"
            LOGGER.info("Arm controller initialized via direct RPi.GPIO backend.")
            self.simulate = False
        except Exception as exc:
            LOGGER.warning("Failed to initialize RPi.GPIO backend (%s).", exc)
            self._gpio_pwm = {}
            self.simulate = True
            self._backend = "sim"

    @staticmethod
    def _clamp_angle(angle: float) -> float:
        return max(0.0, min(180.0, float(angle)))

    def _pose_as_dict(self, pose: ArmPose) -> Dict[str, float]:
        return {
            "base": pose.base,
            "shoulder": pose.shoulder,
            "elbow": pose.elbow,
            "wrist_pitch": pose.wrist_pitch,
            "wrist_roll": pose.wrist_roll,
            "gripper": pose.gripper,
        }

    def _write_joint(self, joint: str, angle: float) -> None:
        clamped = self._clamp_angle(angle)

        if self.simulate:
            LOGGER.debug("[SIM-ARM] joint=%s angle=%.1f", joint, clamped)
            return

        if self._backend == "servokit":
            if self._kit is None:
                return
            channel = self.channel_map[joint]
            self._kit.servo[channel].angle = clamped
            return

        if self._backend == "pigpio":
            if self._pi is None:
                return
            pin = int(self.pin_map[joint])
            pulse = int(500 + (clamped / 180.0) * 2000)
            self._pi.set_servo_pulsewidth(pin, pulse)
            return

        if self._backend == "rpi_gpio":
            pwm = self._gpio_pwm.get(joint)
            if pwm is None:
                return
            duty = 2.5 + (clamped / 180.0) * 10.0
            pwm.ChangeDutyCycle(duty)
            return

    def get_pose_dict(self) -> Dict[str, float]:
        return self._pose_as_dict(self._current_pose)

    def move_to_pose(self, target: ArmPose, duration_s: float = 0.45, steps: int = 16) -> None:
        steps = max(1, int(steps))
        start = self._pose_as_dict(self._current_pose)
        end = self._pose_as_dict(target)
        sleep_s = max(0.0, duration_s) / steps

        for step in range(1, steps + 1):
            ratio = step / float(steps)
            for joint in self.JOINTS:
                angle = start[joint] + (end[joint] - start[joint]) * ratio
                self._write_joint(joint, angle)
            if sleep_s > 0:
                time.sleep(sleep_s)

        self._current_pose = target

    def set_joint_angle(self, joint: str, angle: float) -> None:
        if joint not in self.JOINTS:
            raise ValueError(f"Unknown joint '{joint}'")

        angle = self._clamp_angle(angle)
        self._write_joint(joint, angle)
        self._current_pose = replace(self._current_pose, **{joint: angle})

    def nudge_joint(self, joint: str, delta: float) -> None:
        pose = self._pose_as_dict(self._current_pose)
        self.set_joint_angle(joint, pose[joint] + delta)

    def open_gripper(self, angle: float = 62.0, duration_s: float = 0.2) -> None:
        self.move_to_pose(replace(self._current_pose, gripper=angle), duration_s=duration_s, steps=8)

    def close_gripper(self, angle: float = 22.0, duration_s: float = 0.25) -> None:
        self.move_to_pose(replace(self._current_pose, gripper=angle), duration_s=duration_s, steps=8)

    def home(self) -> None:
        self.move_to_pose(self.HOME_POSE, duration_s=0.4, steps=14)

    def pick_up_sequence(self) -> None:
        """
        Generic pickup sequence for a 5-DOF arm + gripper.
        Tune pose constants for your arm geometry.
        """
        self.move_to_pose(self.PRE_GRAB_POSE, duration_s=0.55, steps=16)
        self.move_to_pose(self.GRAB_POSE, duration_s=0.35, steps=12)
        self.close_gripper(angle=self.LIFT_POSE.gripper, duration_s=0.22)
        self.move_to_pose(self.LIFT_POSE, duration_s=0.5, steps=14)
        self.move_to_pose(self.DROP_POSE, duration_s=0.6, steps=16)
        self.open_gripper(angle=self.HOME_POSE.gripper, duration_s=0.22)
        self.home()

    def close(self) -> None:
        self._kit = None
        if self._pi is not None:
            for joint in self.JOINTS:
                pin = int(self.pin_map[joint])
                self._pi.set_servo_pulsewidth(pin, 0)
            self._pi.stop()
            self._pi = None

        if self._gpio_pwm:
            for pwm in self._gpio_pwm.values():
                try:
                    pwm.ChangeDutyCycle(0.0)
                    pwm.stop()
                except Exception:
                    pass
            self._gpio_pwm = {}
