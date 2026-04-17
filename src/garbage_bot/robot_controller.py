from __future__ import annotations

import logging
import threading
import time
from typing import Dict, Tuple

from .arm_controller import SixServoArmController


LOGGER = logging.getLogger(__name__)

try:
    import serial  # type: ignore
except Exception:
    serial = None

try:
    import pigpio  # type: ignore
except Exception:
    pigpio = None

try:
    import RPi.GPIO as GPIO  # type: ignore
except Exception:
    GPIO = None


class RobotController:
    """
    Sends high-level commands to your motor/arm controller.
    If SIMULATE_ACTUATORS=true, no hardware command is sent.
    """

    def __init__(
        self,
        simulate: bool,
        serial_port: str,
        serial_baud: int,
        motor_driver: str = "auto",
        motor_pins: Tuple[int, int, int, int, int, int] = (12, 5, 6, 20, 21, 13),
        arm_enabled: bool = True,
        arm_driver: str = "auto",
        arm_i2c_address: int = 0x40,
        arm_channels: Tuple[int, int, int, int, int, int] = (0, 1, 2, 3, 4, 5),
        arm_pins: Tuple[int, int, int, int, int, int] = (17, 18, 27, 22, 23, 24),
    ) -> None:
        self.simulate = simulate
        self._serial = None
        self.arm = None
        self._lock = threading.Lock()
        self._pi = None
        self._pwm_ena = None
        self._pwm_enb = None
        self._motor_backend = "sim"
        self.motor_driver = motor_driver.strip().lower()

        try:
            self._ena_pin, self._in1_pin, self._in2_pin, self._in3_pin, self._in4_pin, self._enb_pin = motor_pins
        except ValueError:
            LOGGER.warning("motor_pins must contain 6 values. Using default (12,5,6,20,21,13).")
            self._ena_pin, self._in1_pin, self._in2_pin, self._in3_pin, self._in4_pin, self._enb_pin = (12, 5, 6, 20, 21, 13)

        if not self.simulate:
            if self.motor_driver in {"direct", "direct_pigpio", "pigpio"}:
                self._init_direct_motor_backend()
            elif self.motor_driver in {"serial", "auto"}:
                self._init_serial_motor_backend(serial_port, serial_baud)
                if self._serial is None and self.motor_driver == "auto":
                    self._init_direct_motor_backend()
            else:
                LOGGER.warning("Unknown MOTOR_DRIVER=%s. Falling back to simulation.", self.motor_driver)
                self.simulate = True

        if not self.simulate and self._serial is None and self._pi is None:
            LOGGER.warning("No motor backend initialized; falling back to simulation mode.")
            self.simulate = True

        if arm_enabled:
            try:
                base_ch, shoulder_ch, elbow_ch, wrist_pitch_ch, wrist_roll_ch, gripper_ch = arm_channels
            except ValueError:
                LOGGER.warning("arm_channels must contain 6 values. Using default channel map 0..5.")
                base_ch, shoulder_ch, elbow_ch, wrist_pitch_ch, wrist_roll_ch, gripper_ch = (0, 1, 2, 3, 4, 5)

            try:
                base_pin, shoulder_pin, elbow_pin, wrist_pitch_pin, wrist_roll_pin, gripper_pin = arm_pins
            except ValueError:
                LOGGER.warning("arm_pins must contain 6 values. Using default GPIO map.")
                base_pin, shoulder_pin, elbow_pin, wrist_pitch_pin, wrist_roll_pin, gripper_pin = (17, 18, 27, 22, 23, 24)

            self.arm = SixServoArmController(
                simulate=self.simulate,
                driver=arm_driver,
                i2c_address=arm_i2c_address,
                channel_map={
                    "base": base_ch,
                    "shoulder": shoulder_ch,
                    "elbow": elbow_ch,
                    "wrist_pitch": wrist_pitch_ch,
                    "wrist_roll": wrist_roll_ch,
                    "gripper": gripper_ch,
                },
                pin_map={
                    "base": base_pin,
                    "shoulder": shoulder_pin,
                    "elbow": elbow_pin,
                    "wrist_pitch": wrist_pitch_pin,
                    "wrist_roll": wrist_roll_pin,
                    "gripper": gripper_pin,
                },
            )

    def _init_serial_motor_backend(self, serial_port: str, serial_baud: int) -> None:
        if serial is None:
            LOGGER.warning("pyserial missing; serial motor backend unavailable.")
            return

        try:
            self._serial = serial.Serial(serial_port, serial_baud, timeout=1)
            self._motor_backend = "serial"
            LOGGER.info("Connected actuator serial on %s", serial_port)
        except Exception as exc:
            LOGGER.warning("Serial connection failed (%s).", exc)
            self._serial = None

    def _init_direct_motor_backend(self) -> None:
        if pigpio is None and GPIO is None:
            LOGGER.warning("Neither pigpio nor RPi.GPIO is available for direct motor backend.")
            return

        try:
            pi = pigpio.pi()
            if not pi.connected:
                raise RuntimeError("Cannot connect to pigpio daemon (start pigpiod)")

            for pin in (
                self._ena_pin,
                self._in1_pin,
                self._in2_pin,
                self._in3_pin,
                self._in4_pin,
                self._enb_pin,
            ):
                pi.set_mode(pin, pigpio.OUTPUT)

            pi.set_PWM_frequency(self._ena_pin, 1000)
            pi.set_PWM_frequency(self._enb_pin, 1000)
            pi.set_PWM_range(self._ena_pin, 255)
            pi.set_PWM_range(self._enb_pin, 255)
            self._pi = pi
            self._motor_backend = "pigpio"
            self._motor_set(0.0, 0.0)
            LOGGER.info("Direct L298N motor backend ready on GPIO pins.")
        except Exception as exc:
            LOGGER.warning("Direct motor backend init failed (%s).", exc)
            self._pi = None
            self._init_rpi_gpio_motor_backend()

    def _init_rpi_gpio_motor_backend(self) -> None:
        if GPIO is None:
            LOGGER.warning("RPi.GPIO not available; cannot start direct motor backend.")
            return

        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            for pin in (
                self._ena_pin,
                self._in1_pin,
                self._in2_pin,
                self._in3_pin,
                self._in4_pin,
                self._enb_pin,
            ):
                GPIO.setup(pin, GPIO.OUT)

            self._pwm_ena = GPIO.PWM(self._ena_pin, 1000)
            self._pwm_enb = GPIO.PWM(self._enb_pin, 1000)
            self._pwm_ena.start(0.0)
            self._pwm_enb.start(0.0)
            self._motor_backend = "rpi_gpio"
            self._motor_set(0.0, 0.0)
            LOGGER.info("Direct L298N motor backend ready via RPi.GPIO.")
        except Exception as exc:
            LOGGER.warning("RPi.GPIO motor backend init failed (%s).", exc)
            self._pwm_ena = None
            self._pwm_enb = None

    def _motor_channel(self, in_a: int, in_b: int, en: int, value: float) -> None:
        value = max(-1.0, min(1.0, value))
        duty = int(abs(value) * 255)

        if self._motor_backend == "pigpio" and self._pi is not None:
            if value > 0:
                self._pi.write(in_a, 1)
                self._pi.write(in_b, 0)
            elif value < 0:
                self._pi.write(in_a, 0)
                self._pi.write(in_b, 1)
            else:
                self._pi.write(in_a, 0)
                self._pi.write(in_b, 0)
            self._pi.set_PWM_dutycycle(en, duty)
            return

        if self._motor_backend == "rpi_gpio" and GPIO is not None:
            if value > 0:
                GPIO.output(in_a, GPIO.HIGH)
                GPIO.output(in_b, GPIO.LOW)
            elif value < 0:
                GPIO.output(in_a, GPIO.LOW)
                GPIO.output(in_b, GPIO.HIGH)
            else:
                GPIO.output(in_a, GPIO.LOW)
                GPIO.output(in_b, GPIO.LOW)

            duty_pct = (duty / 255.0) * 100.0
            if en == self._ena_pin and self._pwm_ena is not None:
                self._pwm_ena.ChangeDutyCycle(duty_pct)
            elif en == self._enb_pin and self._pwm_enb is not None:
                self._pwm_enb.ChangeDutyCycle(duty_pct)
            return

    def _motor_set(self, left: float, right: float) -> None:
        if self._motor_backend not in {"pigpio", "rpi_gpio"}:
            return
        self._motor_channel(self._in1_pin, self._in2_pin, self._ena_pin, left)
        self._motor_channel(self._in3_pin, self._in4_pin, self._enb_pin, right)

    def _execute_motor_command(self, command: str) -> None:
        parts = command.strip().split()
        if not parts:
            return

        name = parts[0].upper()
        speed = 0.2
        if len(parts) > 1:
            try:
                speed = float(parts[1])
            except ValueError:
                speed = 0.2
        speed = max(0.05, min(1.0, speed))

        if name == "FORWARD":
            self._motor_set(speed, speed)
        elif name == "BACKWARD":
            self._motor_set(-speed, -speed)
        elif name == "TURN_LEFT":
            self._motor_set(-speed, speed)
        elif name == "TURN_RIGHT":
            self._motor_set(speed, -speed)
        elif name == "SCAN_STEP":
            self._motor_set(-0.18, 0.18)
        elif name == "STOP":
            self._motor_set(0.0, 0.0)

    def _send(self, command: str) -> None:
        with self._lock:
            if self.simulate:
                LOGGER.info("[SIM] %s", command)
                return

            if self._serial is not None:
                self._serial.write((command + "\n").encode("utf-8"))
                self._serial.flush()
                return

            if self._pi is not None or self._motor_backend == "rpi_gpio":
                self._execute_motor_command(command)
                return

            LOGGER.warning("No motor backend available for command: %s", command)

    def scan(self) -> None:
        self._send("SCAN_STEP")

    def stop(self) -> None:
        self._send("STOP")

    def drive(self, action: str, speed: float = 0.20) -> None:
        speed = max(0.05, min(1.0, float(speed)))
        action = action.strip().lower()

        if action == "forward":
            self._send(f"FORWARD {speed:.2f}")
        elif action == "backward":
            self._send(f"BACKWARD {speed:.2f}")
        elif action == "left":
            self._send(f"TURN_LEFT {speed:.2f}")
        elif action == "right":
            self._send(f"TURN_RIGHT {speed:.2f}")
        elif action == "stop":
            self.stop()
        else:
            raise ValueError(f"Unsupported drive action '{action}'")

    def arm_pose(self) -> Dict[str, float]:
        if self.arm is None:
            return {}
        return self.arm.get_pose_dict()

    def arm_set(self, joint: str, angle: float) -> None:
        if self.arm is None:
            raise RuntimeError("Arm is not enabled")
        with self._lock:
            self.arm.set_joint_angle(joint, angle)

    def arm_nudge(self, joint: str, delta: float) -> None:
        if self.arm is None:
            raise RuntimeError("Arm is not enabled")
        with self._lock:
            self.arm.nudge_joint(joint, delta)

    def arm_home(self) -> None:
        if self.arm is None:
            raise RuntimeError("Arm is not enabled")
        with self._lock:
            self.arm.home()

    def align(self, center_x_norm: float) -> None:
        if center_x_norm < 0.45:
            self._send("TURN_LEFT 0.18")
        elif center_x_norm > 0.55:
            self._send("TURN_RIGHT 0.18")
        else:
            self._send("STOP")

    def approach(self, distance_m: float) -> None:
        if distance_m > 0.8:
            speed = 0.24
        elif distance_m > 0.5:
            speed = 0.18
        else:
            speed = 0.12
        self._send(f"FORWARD {speed:.2f}")

    def pick_up_sequence(self) -> None:
        if self.arm is not None:
            self.stop()
            self.arm.pick_up_sequence()
            return

        sequence = [
            ("STOP", 0.15),
            ("ARM_DOWN", 0.35),
            ("GRIP_CLOSE", 0.40),
            ("ARM_UP", 0.35),
            ("DROP_BIN", 0.45),
            ("GRIP_OPEN", 0.30),
        ]
        for command, delay_s in sequence:
            self._send(command)
            time.sleep(delay_s)

    def close(self) -> None:
        if self.arm is not None:
            self.arm.close()
            self.arm = None

        if self._pi is not None:
            with self._lock:
                self._motor_set(0.0, 0.0)
            self._pi.stop()
            self._pi = None

        if self._motor_backend == "rpi_gpio":
            try:
                if self._pwm_ena is not None:
                    self._pwm_ena.ChangeDutyCycle(0.0)
                    self._pwm_ena.stop()
                if self._pwm_enb is not None:
                    self._pwm_enb.ChangeDutyCycle(0.0)
                    self._pwm_enb.stop()
                if GPIO is not None:
                    GPIO.cleanup(
                        [
                            self._ena_pin,
                            self._in1_pin,
                            self._in2_pin,
                            self._in3_pin,
                            self._in4_pin,
                            self._enb_pin,
                        ]
                    )
            except Exception:
                pass
            self._pwm_ena = None
            self._pwm_enb = None

        if self._serial is not None:
            self._serial.close()
            self._serial = None
