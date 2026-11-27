"""只读查询 SO-101 从臂各舵机的温度和状态。"""
import argparse
from datetime import datetime

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="my_follower", help="从臂校准 ID")
    parser.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00",
                        help="从臂串口路径")
    args = parser.parse_args()
    bus = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        temperatures = bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
        timestamp = datetime.now().astimezone()
        limits = bus.sync_read("Max_Temperature_Limit", normalize=False, num_retry=2)
        torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
        status = bus.sync_read("Status", normalize=False, num_retry=2)
    finally:
        bus.disconnect(disable_torque=False)

    print(f"{timestamp:%Y-%m-%d %H:%M:%S %z}  {args.id}")
    print("关节             当前 °C   上限 °C   力矩    状态码")
    for joint, temp in temperatures.items():
        power = "上力" if torque[joint] else "卸力"
        print(f"{joint:15} {temp:7}   {limits[joint]:7}   {power}    {status[joint]}")


if __name__ == "__main__":
    main()
