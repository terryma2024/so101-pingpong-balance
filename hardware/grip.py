"""Clamp the mechanically fixed tray. Smaller raw positions close this follower's jaws."""
import time


def squeeze(bus, target_load):
    """Return settled servo load in 0.1% units. Every active goal is close-only."""
    if not 0 < target_load <= 100:
        raise ValueError("夹紧负载目标须在 (0, 100] 范围。")
    if not bus.is_calibrated:
        raise RuntimeError("从臂校准与本机记录不符。")
    calibration = bus.calibration["gripper"]
    if calibration.drive_mode != 0:
        raise RuntimeError("此夹爪的闭合方向未经验证。")

    def read(register):
        return bus.read(register, "gripper", normalize=False, num_retry=2)

    max_temp = read("Max_Temperature_Limit")

    def load_sample():
        status = read("Status")
        temp = read("Present_Temperature")
        load = abs(read("Present_Load"))
        if status or temp >= max_temp - 5 or load >= 120:
            raise RuntimeError(f"停止补紧。夹爪状态 {status}，温度 {temp}°C，负载 {load/10:.1f}%。")
        return load

    if read("Operating_Mode") != 0:
        raise RuntimeError("夹爪未处于位置模式。")
    load_sample()
    enabled = read("Torque_Enable")
    if enabled not in (0, 1):
        raise RuntimeError("夹爪力矩状态异常。")
    limit = min(read("Torque_Limit"), 120)
    if limit < target_load:
        raise RuntimeError("现有力矩上限低于目标，停止补紧。")
    bus.write("Torque_Limit", "gripper", limit)
    if read("Torque_Limit") != limit:
        raise RuntimeError("夹爪力矩上限回读不符。")
    present = read("Present_Position")
    if not calibration.range_min < present <= calibration.range_max:
        raise RuntimeError("夹爪开度超出可补紧范围。")
    if enabled:
        command = read("Goal_Position")
        if not calibration.range_min <= command <= present or present - command > 48:
            raise RuntimeError("已有夹爪目标与实测位置不符，请检查夹持状态。")
    else:
        command = present
        bus.write("Goal_Position", "gripper", command, normalize=False)
        if read("Goal_Position") != command:
            raise RuntimeError("夹爪持位目标回读不符。")
        bus.enable_torque("gripper", num_retry=2)
        time.sleep(0.25)

    # Bound total compression relative to the measured opening, including prior preload.
    end = max(calibration.range_min, present - 48)
    while True:
        if read("Torque_Enable") != 1:
            raise RuntimeError("夹爪已卸力。")
        load = load_sample()
        if load >= target_load:
            time.sleep(0.4)
            settled = load_sample()
            if settled >= target_load:
                return settled
        if command <= end:
            raise RuntimeError("已达到本次允许的闭合行程，未确认夹紧负载。")
        command -= 1
        bus.write("Goal_Position", "gripper", command, normalize=False)
        time.sleep(0.25)
