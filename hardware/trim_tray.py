"""Manually trim tray pitch and roll from the currently held pose with the terminal arrow keys."""
import argparse
import curses
import sys

PITCH, ROLL = "wrist_flex", "wrist_roll"
WRISTS = [PITCH, ROLL]


class WristTrim:
    """Bounded manual adjustments relative to the live, loaded wrist goals."""

    def __init__(self, bus, origin=None):
        self.bus = bus
        if not bus.is_calibrated or any(bus.sync_read("Operating_Mode", WRISTS, num_retry=2).values()):
            raise RuntimeError("请先核对从臂校准及腕部两轴的位置模式。")
        self.max_temp = bus.sync_read("Max_Temperature_Limit", num_retry=2)
        self.check_hold()
        self.goals = bus.sync_read("Goal_Position", WRISTS, num_retry=2)
        self.start = dict(self.goals if origin is None else origin)
        self.limits = {}
        for joint in WRISTS:
            cal = bus.calibration[joint]
            resolution = bus.model_resolution_table[bus.motors[joint].model]
            self.limits[joint] = (cal.range_max - cal.range_min) * 180 / (resolution - 1)

    def check_hold(self):
        if not all(value == 1 for value in self.bus.sync_read("Torque_Enable", num_retry=2).values()):
            raise RuntimeError("请先运行 hardware.init_tray --retighten，使五轴和夹爪持位。")
        temps = self.bus.sync_read("Present_Temperature", num_retry=2)
        status = self.bus.sync_read("Status", num_retry=2)
        for joint in self.max_temp:
            pause_at = self.max_temp[joint] - 2
            if temps[joint] >= pause_at:
                raise SystemExit(
                    f"{joint} 当前 {temps[joint]}°C，程序暂停线 {pause_at}°C，舵机配置上限 {self.max_temp[joint]}°C，状态 {status[joint]}。"
                    "请取下球、托稳整臂和托盘，再卸力冷却。待冷却后恢复预设持位，再运行原命令继续。"
                )
            if status[joint]:
                raise RuntimeError(f"{joint} 状态 {status[joint]}，温度 {temps[joint]}°C。微调已停止。")

    def step(self, joint, delta):
        if joint not in WRISTS or delta not in (-1, 1):
            raise ValueError("腕部每次只允许微调 1°。")
        self.check_hold()
        goal = self.goals[joint]
        candidate = goal + delta
        if abs(candidate - self.start[joint]) > 15 or abs(candidate) > self.limits[joint]:
            return False
        if abs(goal - self.bus.read("Present_Position", joint, num_retry=2)) > 8:
            raise RuntimeError(f"{joint} 与目标偏差超过 8°，停止发送指令。")
        self.bus.write("Goal_Position", joint, candidate, num_retry=2)
        self.goals[joint] = candidate
        return True


def adjust(screen, bus, reverse=False, reverse_roll=False, *, sample_label=None, origin=None):
    trim = WristTrim(bus, origin)
    up = 1 if reverse else -1
    left = -1 if reverse_roll else 1
    steps = {curses.KEY_UP: (PITCH, up), curses.KEY_DOWN: (PITCH, -up),
             curses.KEY_LEFT: (ROLL, left), curses.KEY_RIGHT: (ROLL, -left)}
    message = ""
    screen.keypad(True)
    screen.timeout(300)
    while True:
        actual = bus.sync_read("Present_Position", WRISTS, num_retry=2)
        lines = ["UP/DOWN: tip up/down   LEFT/RIGHT: lower left/right edge   q: hold and quit"]
        if sample_label is not None:
            lines[:0] = [sample_label, "↑ 抬远端  ↓ 降远端  ← 降左缘  → 降右缘（每次 1°）",
                         "移开手和尺，等球静止。Enter 采 30 帧，q 暂停。"]
        for joint in WRISTS:
            lines.append(f"{joint}: goal {trim.goals[joint]:.2f}   actual {actual[joint]:.2f}"
                         f"   trim {trim.goals[joint] - trim.start[joint]:+.1f} deg")
        lines.append(message)
        height, width = screen.getmaxyx()
        screen.erase()
        for row, line in enumerate(lines[:height]):
            if width > 1:
                screen.addnstr(row, 0, line, width - 1)
        screen.refresh()
        key = screen.getch()
        if key in (ord("q"), ord("Q")):
            if sample_label is not None:
                return None
            return dict(trim.goals)
        if sample_label is not None and key in (10, 13, curses.KEY_ENTER):
            trim.check_hold()
            return dict(trim.goals)
        if key not in steps:
            continue
        joint, step = steps[key]
        if trim.step(joint, step):
            message = ""
        else:
            message = f"{joint}: limit reached (15 deg per session or calibrated travel)."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="my_follower")
    parser.add_argument("--reverse", action="store_true", help="reverse the up/down mapping for this mounting")
    parser.add_argument("--reverse-roll", action="store_true", help="reverse only the left/right mapping")
    args = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("请在交互终端运行，以便读取方向键。")

    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower

    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    try:
        final = curses.wrapper(adjust, bus, args.reverse, args.reverse_roll)
        print(f"微调结束。保持目标角：腕俯仰 {final[PITCH]:.2f}°，腕滚转 {final[ROLL]:.2f}°。")
    except KeyboardInterrupt:
        print("微调结束。")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
