#!/usr/bin/env python3
"""Publish CAT Joy-Con buttons as EVA operator events."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Joy
from std_msgs.msg import String

RIGHT_JOY_BUTTONS = {
    0: "rollout_toggle",
    1: "rollout_reset",
    2: "start_or_cancel",
    3: "accept",
    4: "gripper_right_open",
    5: "gripper_right_close",
}

# Buttons whose long press publishes a separate action instead of the tap one.
RIGHT_JOY_HOLD_BUTTONS = {
    2: "arm_toggle",
}

LEFT_JOY_BUTTONS = {
    4: "gripper_left_open",
    5: "gripper_left_close",
}

# D-pad directions mapped to method-agnostic learner events, consumed by a
# learner policy server (see src/policy_client/learner.py for the protocol):
# up scores the episode +1, down scores it -1, left/right hand control to
# the learned policy. Servers ignore the labels they do not know.
DPAD_EVENT_LABELS = {
    "up": "learner_success",
    "down": "learner_fail",
    "left": "learner_switch_policy",
    "right": "learner_switch_policy",
}

#: Left-pad button indices for each d-pad direction, calibrated on the CAT
#: Joy-Con (2026-09-28); other buttons keep their stock XYAB mapping.
DPAD_BUTTONS = {"up": 0, "down": 1, "left": 2, "right": 3}

#: Same-direction repeats within this window publish only once.
DPAD_DEBOUNCE_S = 0.5


class JoyButtonEdgeAdapter:
    """Convert Joy buttons into tap and long-press operator button labels.

    A rising edge starts a hold timer. Releasing before ``hold_ms`` publishes
    the tap label; keeping the button pressed past ``hold_ms`` publishes the
    hold label exactly once and swallows the tap.
    """

    def __init__(
        self,
        button_map: dict[int, str],
        hold_map: dict[int, str] | None = None,
        hold_ms: int = 600,
        clock=time.monotonic,
    ) -> None:
        self.button_map = dict(button_map)
        self.hold_map = dict(hold_map or {})
        self.hold_ms = max(1, int(hold_ms))
        self.clock = clock
        self.previous_buttons: list[int] = []
        self.pressed_at: dict[int, float] = {}
        self.hold_fired: set[int] = set()

    def update(self, buttons: Sequence[int]) -> list[str]:
        current = [int(value) for value in buttons]
        now = self.clock()
        labels: list[str] = []
        for index in sorted(set(self.button_map) | set(self.hold_map)):
            was_pressed = (
                bool(self.previous_buttons[index]) if index < len(self.previous_buttons) else False
            )
            is_pressed = bool(current[index]) if index < len(current) else False
            if is_pressed and not was_pressed:
                self.pressed_at[index] = now
                self.hold_fired.discard(index)
            elif (
                is_pressed
                and index in self.hold_map
                and index in self.pressed_at
                and index not in self.hold_fired
            ):
                if now - self.pressed_at[index] >= self.hold_ms / 1000.0:
                    self.hold_fired.add(index)
                    labels.append(self.hold_map[index])
            elif not is_pressed and was_pressed:
                if index in self.pressed_at and index not in self.hold_fired:
                    labels.append(self.button_map[index])
                self.pressed_at.pop(index, None)
                self.hold_fired.discard(index)
        self.previous_buttons = current
        return labels


class DpadEventAdapter:
    """Convert left-pad d-pad button edges into learner operator labels.

    Edge-triggered with a per-direction debounce; hold duration carries no
    meaning.
    """

    def __init__(
        self,
        button_map: dict[str, int],
        debounce_s: float = DPAD_DEBOUNCE_S,
        clock=time.monotonic,
    ) -> None:
        self.button_map = dict(button_map)
        self.debounce_s = debounce_s
        self.clock = clock
        self.previous_buttons: list[int] = []
        self.last_fired: dict[str, float] = {}

    def _fire(self, label: str, now: float) -> str | None:
        if now - self.last_fired.get(label, -1e9) < self.debounce_s:
            return None
        self.last_fired[label] = now
        return label

    def update(self, msg: Joy) -> list[str]:
        now = self.clock()
        labels: list[str] = []
        current = [int(value) for value in msg.buttons]
        for direction, index in sorted(self.button_map.items()):
            was = (
                bool(self.previous_buttons[index]) if index < len(self.previous_buttons) else False
            )
            is_now = bool(current[index]) if index < len(current) else False
            if is_now and not was:
                fired = self._fire(DPAD_EVENT_LABELS[direction], now)
                if fired:
                    labels.append(fired)
        self.previous_buttons = current
        return labels


class CatOperatorButtonNode(Node):
    """Subscribe to Joy-Con Joy messages and publish operator event labels."""

    def __init__(
        self,
        left_joy_topic: str,
        right_joy_topic: str,
        output_topic: str,
        hold_ms: int = 600,
    ) -> None:
        super().__init__("eva_cat_takeover_button_agent")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.left_adapter = JoyButtonEdgeAdapter(LEFT_JOY_BUTTONS, hold_ms=hold_ms)
        self.right_adapter = JoyButtonEdgeAdapter(
            RIGHT_JOY_BUTTONS, RIGHT_JOY_HOLD_BUTTONS, hold_ms
        )
        self.dpad_adapter = DpadEventAdapter(button_map=dict(DPAD_BUTTONS))
        self.pub = self.create_publisher(String, output_topic, 10)
        self.create_subscription(
            Joy,
            left_joy_topic,
            lambda msg: self.on_joy(self.left_adapter, msg, apply_dpad=True),
            qos,
        )
        self.create_subscription(
            Joy,
            right_joy_topic,
            lambda msg: self.on_joy(self.right_adapter, msg),
            qos,
        )
        self.get_logger().info(
            f"Publishing CAT operator buttons from {left_joy_topic}, "
            f"{right_joy_topic} to {output_topic} (hold {hold_ms} ms)"
        )
        self.get_logger().info(
            f"D-pad learner events from {left_joy_topic} (buttons={DPAD_BUTTONS})"
        )

    def publish_button(self, label: str) -> None:
        message = String()
        message.data = label
        self.pub.publish(message)
        self.get_logger().info(f"operator button {label}")

    def on_joy(self, adapter: JoyButtonEdgeAdapter, msg: Joy, apply_dpad: bool = False) -> None:
        buttons = list(msg.buttons)
        if buttons != adapter.previous_buttons:
            stamp = msg.header.stamp
            self.get_logger().info(
                f"joy edge side={'left' if apply_dpad else 'right'} "
                f"stamp={stamp.sec}.{stamp.nanosec:09d} "
                f"previous={adapter.previous_buttons} buttons={buttons}"
            )
        for label in adapter.update(msg.buttons):
            self.publish_button(label)
        if apply_dpad and self.dpad_adapter is not None:
            for label in self.dpad_adapter.update(msg):
                self.publish_button(label)


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left-joy-topic", default="/joy_left")
    parser.add_argument("--right-joy-topic", default="/joy_right")
    parser.add_argument("--topic", default="/eva/operator_action")
    parser.add_argument("--hold-ms", type=int, default=600)
    return parser.parse_args(remove_ros_args(args)[1:])


def main(args: list[str] | None = None) -> None:
    parsed = parse_args(args)
    rclpy.init(args=args)
    node = CatOperatorButtonNode(
        parsed.left_joy_topic,
        parsed.right_joy_topic,
        parsed.topic,
        parsed.hold_ms,
    )
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
