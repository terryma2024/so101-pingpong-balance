# SO-101 ping-pong ball balancing

本项目当前训练 SO-101 在四瓣扇上受推后回中并持续留球。下方动图及其 10 秒成绩来自原作者的标准球拍实验。本机的训练与评测见[四瓣扇五轴 PPO](#四瓣扇停稳轻推后的五轴-ppo)。

A low-cost [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm balances a ping-pong ball on a table-tennis paddle. **The wrist camera is its
only sensor for the ball**; the rest is the arm's own joint readings. The controller is trained with PPO in MuJoCo and runs unchanged on the real arm.

![SO-101 arm balancing a ping-pong ball on a paddle in MuJoCo](assets/demo.gif)

*The trained controller in simulation, with two gentle kicks to the ball.* Real arm: [video on X](https://x.com/zecicc/status/2118380170662863229).

**Results:** 97.5% of episodes balanced for 10 s in randomized sim (latency 0–4 frames, soft servos, noisy ball state); 113/120 in sim with
the full camera pipeline; balances on the real arm.

## How it works

```
wrist camera (640x480 -> 128x96)
  -> detector     orange-blob colour threshold: x, y, radius, visible            perception/detector.py
  -> estimator    MLP on the last 3 detections -> ball position on the paddle    perception/estimator.py  (trained in sim)
  -> FdVel        velocity = filtered finite differences of the positions        perception/velocity.py
  -> controller   PPO MLP -> 5 joint-position deltas, 30 Hz                      sim/ppo.py, sim/train_controller.py
```

The paddle is clamped edge-on to the wrist camera, so the camera sees it from the side and the ball near one image column.

What made sim-to-real work: **train the controller with the real system's flaws from the start**.
- Control latency randomized over 0–4 frames (0–133 ms), with the last 3 actions in the observation.
- Soft, randomized servo gains (cheap servos sag and lag).
- The ball state the controller sees is noisy like the estimator's output, and its velocity comes from the **same finite-difference filter** the
  robot uses. A controller trained on exact velocity failed completely on camera-derived velocity.

What did **not** work: an end-to-end CNN policy on wrist images (behaviour cloning + DAgger from the PPO controller). It was fine in sim but
barely saw the real ball. A plain colour detector + a tiny estimator replaced it.

## Install

```bash
git clone https://github.com/zecice/so101-pingpong-balance && cd so101-pingpong-balance
uv sync                      # sim only
uv sync --extra hardware     # + LeRobot / Feetech drivers for the real arm
```
Uses [uv](https://docs.astral.sh/uv/); `uv sync` installs the exact tested versions from `uv.lock` (pip install is not set up).
Run everything from the repo root. Developed on Linux (laptop with an RTX A1000, 16 GB RAM); the code avoids Linux-only calls, but macOS and
Windows are untested. On macOS the live viewer must be started with `mjpython` instead of `python`.
Training needs ~5 GB of free RAM by default; see the note under training if you have less.

## Try it in sim (no arm needed)

```bash
uv run python -m sim.view_controller --rand                    # live viewer, pretrained controller
uv run python -m sim.eval_policy --episodes 40                 # controller success per latency (true ball state)
uv run python -m perception.estimator --eval weights/estimator.pt --latency 0,2,4 --workers 4 --servo-rand --episodes 40
                                                               # full camera pipeline in sim
```

### Train the controller (~29M steps, ~2 h: sim on 6 CPU cores, network on the GPU)

Default: 6 workers x 4 envs = 24 parallel sims x 128 steps = 3072 samples per iteration.
- Fewer CPU cores: keep the 24 envs on fewer workers (`--workers 3 --envs-per-worker 8`).
- Less RAM: use fewer envs and more steps, to keep the batch size (`--workers 3 --envs-per-worker 4 --steps 256`, ~2.5 GB).

Only the default settings were used for the released weights.

```bash
uv run python -m sim.train_controller --name my_controller --iters 9500 --act-hist 3 --grip-rot -90 --max-latency 4 --home-penalty 0.1 --servo-rand --ball-noise 1.0
```
Add `--wandb` for logging (after `uv sync --extra wandb`, plus `--extra hardware` if you also use the arm). `weights/controller.pt` is the best checkpoint of a run with this command.

本机四瓣扇训练可用 `--session-center` 指定手动调平后保存的五轴实测角和持位目标。训练器采用本机腕俯仰模型，并按本轮实测角和目标之差补偿肘部静态偏差。例如：

```bash
.venv/bin/python -m sim.train_controller --name fan_tilt_05 --act-hist 3 \
  --session-center logs/real_110536_dry.npz --measured-mount --residual-tilt-deg 0.5
```

`--residual-tilt-deg 0.5` 表示每回合分别为左右、柄尖两个方向采样 ±0.5° 以内的初始坡度，其中 20% 的回合从水平开始。重力方向在整回合固定，策略从球与关节观测中获得反馈。运行水平对照时换一个训练名并设为 `--residual-tilt-deg 0`。省略倾角选项时使用模型原始重力方向。默认从头训练。

`--measured-mount` 载入本机激光测距约束的扇托位置和九点拟合的腕相机位姿。PPO 使用球状态训练。下列离线评测可单独检验腕相机对闭环的影响。

### 四瓣扇停稳轻推后的五轴 PPO

本机的目标是在仿真和实物四瓣扇上，让球停稳后再受轻推，通过五轴连续控制带动扇面调平，使球回到中心并继续留住。策略每秒输出 30 次肩旋转、肩抬升、肘屈伸、腕俯仰、腕滚转五个目标增量。夹爪保持夹紧。真机记录提供装夹、起始五轴姿态、扇面坡度、接触参数以及腕视数据的收帧间隔和延迟。策略只读取可在真机上获得的球位、滤波球速、五轴关节状态及最近三拍动作。

在有 CUDA 和 MJWarp 的主机上，下面的配置从随机权重开始训练。112 个世界共享一份 PPO 网络，每次更新采集 3,584 个控制步。每个世界中的五轴都受位置舵机和物理动力学驱动。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m sim.train_controller \
  --fan-recovery --mjwarp-worlds 112 --recorded-camera --training-contact-speed world --name five-axis-ppo-fan-repro \
  --iters 450 --steps 32 --recovery-step-rad 0.009 --initial-std 0.18 \
  --lr 0.00025 --gamma 0.997 --lam 0.97 --save-every 25 --seed 4286
```

仿真用真值判定停稳和打分。球在中心 10 mm 内连续一秒，路径不足 2 mm，最后 0.2 秒的平均位移速率低于 2 mm/s 时才施加轻推。策略在训练和部署时都看不到推球时刻或方向。成功要求球受推后确实离开中心、回到圈内并在结束时再次停稳，推后至少观察 5 秒，全程留球且通过 60 mm 球位和关节行程检查。评测中从放球起持续控制，全部起点都计入分母。加 `--start-settled` 可单独测量球已在扇面静置满一秒时的接管效果。

这份[五轴 PPO 权重](weights/fan_recovery_5axis.pt)来自上述配置的第 450 次更新，共 1,612,800 步。训练时按球在世界坐标系的速度计算滚阻。独立评测按球相对运动扇面的切向速度计算滚阻，并更换接触模型、姿态、推球方向和相机种子。运行以下命令可打开 MuJoCo 演示或在原生 CPU MuJoCo 上复算。交互窗口中按 `1` 可沿扇面随机方向轻推一次，左上角显示推球速度和球距中心的距离。加 `--manual-push` 后由按键触发轻推，可在同一回合多次按键。`P` 暂停或继续，`R` 重置当前场景，`N` 切到下一场。省略 `--manual-push` 时，环境会在首次停稳后自动轻推一次。

```sh
.venv/bin/python -m sim.view_controller --controller weights/fan_recovery_5axis.pt --start-settled --manual-push
.venv/bin/python -m sim.eval_fan_recovery weights/fan_recovery_5axis.pt \
  outputs/five-axis-recovery/holdout-active.json --split holdout \
  --modes ppo fixed freeze freeze-wrist freeze-roll freeze-pitch
.venv/bin/python -m sim.eval_fan_recovery weights/fan_recovery_5axis.pt \
  outputs/five-axis-recovery/holdout-settled.json --split holdout --start-settled
.venv/bin/python -m sim.eval_fan_recovery weights/fan_recovery_5axis.pt \
  outputs/five-axis-recovery/holdout-repeated.json --split holdout --horizon 60 --pushes 3
```

每项独立评测覆盖 64 种条件，由 2 个接触模型、2 个起始姿态、8 个推球方向和 2 档推球速度（35、62 mm/s）组合而成。下表各列都以全部 64 次为分母。“完成回中”要求每次计划的轻推都发生，且球在每次受推后离开中心圈，又返回并停稳。

| 五轴 PPO 评测 | 收到全部计划轻推 | 全程留球并通过行程检查 | 完成回中 |
|---|---:|---:|---:|
| 球已停稳时接管，单推，15 秒 | 64/64 | 64/64 | 45/64 |
| 从放球起接管，单推，15 秒 | 58/64 | 64/64 | 28/64 |
| 从放球起接管，计划三推，60 秒 | 39/64 | 64/64 | 17/64 |

在球已停稳的单推评测中，推后冻结腕部俯仰和滚转目标、其余三轴继续由 PPO 控制，严格回中为 0/64。从放球起接管时，同样冻结腕部两轴后为 6/64，单独冻结滚转为 7/64，单独冻结俯仰为 25/64。

本机真机验收待接入。真机五轴入口为 `hardware.run_real --from-current --controller weights/fan_recovery_5axis.pt`，动作幅度从权重读取，每轴每拍最大 0.009 rad。现场准备、相机和串口参数见下文“从本轮停球姿态启动动态平衡”。

### 本机 Real2Sim 离线验收

在项目根目录运行以下命令。默认使用发布权重、五个留出点的原图、两轮持位日志和两段松手录像提取的轨迹与收帧时间。数据位置见 [输入清单](sim/my_follower_validation.json)，原始实验记录保存在本机的 `logs/` 和 `outputs/`。

```bash
.venv/bin/python -m sim.validate_follower \
  --out outputs/assembly/20261127/integrated/paired-report.json
```

每组使用相同的 10 个球起点，比较精确状态、每拍新腕图及按实测节奏更新的腕图。终端打印每组成功数与持球时间中位数，JSON 还保存逐点投影误差、五轴持位误差、松手后轨迹误差和每个起点的结果。用 `--controller PATH` 可评测其他权重。回放以主机收帧时刻近似曝光时刻，图像按 480 Hz 物理步生成，30 Hz 控制周期读取最近一帧。

### Train the estimator

```bash
uv run python -m perception.estimator --name my_estimator --frames 500000
```
Collects 500k frames of simulated wrist-camera detections while the controller balances with heavy action noise, then trains. The shipped
`weights/estimator.pt` was trained the same way with an earlier controller.

## Real arm

Hardware: SO-101 follower, wrist camera, a paddle or fan tray already secured in the gripper, edge-on to the camera, an orange ball.

**Safety:** the arm moves on its own and stays powered after the scripts exit. Keep clear of it and be ready to press Ctrl+C. To release it, hold the arm and run `hardware.torque_off`.

```bash
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower_arm   # initial calibration, before fitting the tray
uv run python -m hardware.run_real --grip-only   # close on the mounted tray, then go home if saved
uv run python -m hardware.pose_guide      # once: hold the arm, it goes limp; level the paddle, Ctrl+C -> hardware/home.json
uv run python -m hardware.run_real        # clamp the mounted tray, go home and wait for the ball
uv run python -m hardware.torque_off      # arm goes limp (hold it!)
```
If your arm is already calibrated under another name, pass `--id <name>` to the hardware scripts.
The home pose depends on each arm's calibration, so everyone makes their own (`hardware/home_example.json` is mine, for the format).
`--port` defaults to `/dev/ttyACM0` (macOS: `/dev/tty.usbmodem...`, Windows: `COM3` etc.; `lerobot-find-port` tells you).
`--cam` defaults to `/dev/video4`; a camera index like `--cam 0` works on every OS.

Things that mattered on the real arm:
- **Servo P gain 32**, not LeRobot's default 16: at 16 the arm sags and ignores 4–7° commands. `run_real.py` sets it.
- **Level home pose.** A few degrees of tilt and the ball runs off: the policy has no integral action.
- **Gripper:** squeeze by indicated load (default 7%), never command "fully closed" on the paddle. A stall trips the Feetech overload protection and the
  motor drops off the bus until a power cycle.
- Measure your own latency with `uv run python -m hardware.measure_latency PORT CAMERA` (after `--grip-only`, paddle in): the controller is trained for 0-4 extra 33 ms steps.

### 本机卸力前回位

通过侧相机核对扇托和回位空间，确认空托盘、路径清空后，在仓库根目录运行：

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.torque_off --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00
```

这台从臂的五轴会以最高 15°/s 回到[实测卸力位](hardware/my_follower_park.json)。回位期间夹爪保持原有夹持。五轴连续三次读回均在目标 ±2° 内后，程序再持位 2 秒，自动给六个舵机卸力并读回确认。本机正常回位卸力可以自主执行。若五轴已经全部卸力，程序直接完成卸力确认。回位遇到温度保护或跟踪超差时，程序停止回位。此时如需立即卸力，先实际托稳机械臂和扇托，再在同一条命令后加 `--immediate`。

### 本机扇托盘初始化

扇柄用胶带和垫片固定在上下两爪之间后，取下乒乓球，清空托盘的运动范围，在仓库根目录运行以下命令。命令启动后机械臂会自动动作。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.init_tray --id my_follower --retighten \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00
```

程序先原位夹紧扇柄，再驱动五轴到预设姿态。本机初始化就位时，五轴指令的峰值速度为 15°/s。夹爪全程只收紧，默认目标为舵机负载读数 7%（`--grip-load 70`）。对本机 `my_follower`，加上 `--retighten` 会在到位后按需补紧，再根据编码器回读依次调整肘关节、腕滚转和腕俯仰。如果五轴已上力、底座和肩关节在容差内，且肘部和两腕各自距实测参考不超过 1°，程序沿用当前持位目标直接微调。最终仍按下述容差验收。粗回位时用停球姿态的实测参考检查 5° 误差，另行检查指令与实测角之间的跟踪偏差。腕俯仰须连续 5 秒保持在 **25.495° ±0.15°** 内，同时其余四轴须各自处于下表实测参考的 ±0.35° 内。若指定 `--wrist-roll`，滚转轴按指定角度核对。

| 角度（°） | 底座 | 肩关节 | 肘关节 | 腕俯仰 | 腕滚转 |
|---|---:|---:|---:|---:|---:|
| 粗回位指令 | 0.132 | −37.055 | 10.857 | 23.736 | 4.352 |
| 手调姿态实测参考 | 0.044 | −36.967 | 15.780 | 25.495 | 4.615 |

看到“持位复核通过”和“已到达预设姿态”后，将球轻放在中心观察 5 秒。微调每个可调轴最多发出 15 次指令，若达到行程或次数限制仍超差，程序报告最后的实测角并停止微调。只运行 `hardware.init_tray --id my_follower` 时，五轴使用[粗回位目标](hardware/my_follower_tray_goals.json)。

#### 查询舵机温度

在仓库根目录、从臂串口空闲时运行。命令只读查询一次，显示时间、六个关节的当前温度、配置温度上限、上力状态和状态码。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python -m hardware.temperature
```

默认使用本机从臂的 USB by-id 路径和校准 ID `my_follower`，可用 `--port` 和 `--id` 指定其他设备。

#### 用方向键微调扇面俯仰和侧倾

机械臂已经夹紧并持位时，在仓库根目录的交互终端运行以下命令。程序直接从当前角度进入手调，按下方向键才会移动手腕。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.init_tray --manual --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00
```

若要先初始化，取下球后使用 `--retighten --manual`，完成粗回位和补紧后直接进入手调，最终姿态由本次放球结果确定。每点按一次方向键，对应的腕部关节目标改变 1°。左右方向以从扇柄看向扇面远端为准。

| 按键 | 扇面动作 | 关节 |
|---|---|---|
| ↑ / ↓ | 抬高 / 降低远端 | 腕俯仰 |
| ← / → | 降低左边缘 / 降低右边缘 | 腕滚转 |
| q | 退出并保持最后的目标角 | 两轴持位 |

终端分别显示两轴的目标角、实测关节角和累计调整量。每轴每次运行的微调范围为起始目标 ±15°。球在中心停稳后按 **q**，`init_tray` 会打印五轴实测角和持位目标，机械臂继续持位。若装配方向相反，可用独立命令 `hardware.trim_tray` 的 `--reverse` 或 `--reverse-roll` 反转对应按键。

微调只作用于当前持位。下次执行 `hardware.init_tray` 会重新使用原来的预设角度。

#### 双相机轻推录像中的调平

机械臂和夹爪已持位时，在仓库根目录打开录像窗口。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.release_trial --session outputs/physical-zero-live
```

点按方向键可直接微调手腕，每次 1°，方向同上表。先把球轻放在扇面中心，移开手，停稳后按 **C** 记录本次中心和五轴角度。再次微调后需重新按 **C**。向扇尖轻推一次，松手后立即在录像窗口按 **Enter**；球可以继续滚动。程序再录 2 秒并保存最近最多 60 秒的本次录像。**Esc** 结束待采集，机械臂继续持位。

每次运行的数据位于独立的 `release-trim-*` 目录。每次调节记录在 `events.jsonl`，`capture.npz` 保存双相机帧时间和对应的中心文件路径。Enter 标记的是按键时刻，实际松手时刻可从侧视录像回看。

测从静止开始的滚动时，在同一条录像命令加 `--stationary`。窗口只读舵机，保持空托姿态量好四点高度，再将球扶在中心至静止，轻轻抬手并立即按 **Enter**。双相机继续录 5 秒。每次试验单独保存至 `release-stationary-*`，其中 `release-pose.npz` 记录本次按键时的五轴实测角和持位目标。

#### 测量球在扇面上的留存时间

空扇面已经在工作位持位时，可在仓库根目录启动双相机固定持位对照，最后一个参数是新的采集目录。

```bash
PYTHONPATH=. /data/work/venvs/so101-real-lerobot-061/bin/python \
  experiments/2026-11-28-tilt/retention_baseline.py outputs/retention-fixed-01
```

把球轻放在实物中心附近，松手、手移开后按 Enter。窗口持续观察，可按 Esc 结束。记录包含按键前最多 10 秒的画面，之后按 30 秒分段保存双视角 MJPEG 和逐帧时间戳。腕视坐标单位为 mm，侧视坐标为像素。用侧视核对手离球与首次离面的时刻，两者之差就是留存时间；结束时球仍在扇面则报告已观察到的下限。程序单独记录腕视首次达到径向 60 mm 的时刻。固定持位对照全程只读。

同一起点的真球主动试验使用上述命令加 `--mode brake`，并指定新的采集目录。窗口标题显示“速度反馈制动”。将球轻放在中心附近，手离开后按 Enter，程序复核起始腕位并启用制动。球保持静止时双腕继续持位。检测到运动后，程序按腕相机估计的球速和实测执行延迟计算目标，每个控制周期最多调整 2 个计数。触及 60 mm、任一相机丢失球心或控制周期超时时停止追加指令，继续录像。比较两种模式时使用相近的实测起点与初速，分别记录手离球、首次发令和离面时刻。

空扇面上的硬件在环对照使用实测腕部编码器驱动模拟球。结束放球窗口、取下真球并核对侧视后，在已验证的起始腕位运行下列命令。固定持位组用 `--mode fixed`，主动组用 `--mode brake`，每组从相同腕位、初速和接触参数单独启动，输出到不同目录。主动组会实际移动双腕。观察持续到模拟球越过扇缘模型或达到 60 秒，60 mm 触线时锁住最近指令并继续计时。

```bash
PYTHONPATH=. /data/work/venvs/so101-real-lerobot-061/bin/python \
  experiments/2026-11-28-tilt/retention_hil.py outputs/retention-hil-fixed-01 \
  --launch observed_right --mode fixed --contact-fit nov30-paired-hold-real
```

#### 从本轮停球姿态启动动态平衡

1. 已经持位时用 `hardware.init_tray --id my_follower --manual` 微调。如果从卸力状态开始，先取下球，运行 `hardware.init_tray --id my_follower --retighten --manual`。
2. 将球轻放在中心，确认松手后能停稳 5 秒。按 **q** 退出手调，保持上力。已确认停稳的姿态可以直接用于下一步。
3. 在仓库根目录运行下方命令。启动命令即确认使用此刻姿态。程序读取五轴实测角作为本轮零位，读取五轴持位指令作为控制输出起点，沿用当前舵机增益和夹紧状态。连续检测到球后开始闭环。第一次核对时在命令末尾加 `--dry --seconds 5`，只计算并记录动作。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.run_real --from-current --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00 \
  --cam /dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0
```

本机 `--from-current` 的干跑和实机会使用同一份五点视觉校正。关节观测和 `--max-dev` 均以本轮零位为基准。按 **Ctrl+C** 结束并保持最后目标。日志中的 `home_deg` 和 `hold_goal_deg` 保存本轮起点，`joint_names` 记录关节顺序。下次运行会重新读取当时的姿态。

本机两轴候选控制器使用 `--tilt-feedback`。在同一姿态下用双相机调平窗口的 **C** 键记录中心，取生成的 `center-*.npz` 作为 `--physical-zero`。在上方命令中追加以下参数做只读预演，将文件名替换为本轮中心记录。

```bash
--tilt-feedback --physical-zero "$center_file" --dry --seconds 3 --observe-after 1 --max-dev 2 --max-ball 6 --lost 1
```

该模式用腕相机球心相对标记位置及其速度计算肘部和腕滚转的目标角。目标相对标记时的持位角最多偏移 1.8°，每个控制周期最多变化 0.18°。有效球心到实物标记中心的二维距离达到 60 mm、控制中丢球或摄像头超过 250 ms 没有新帧时，控制停止。试验时让出运动范围，移除 `--dry` 后程序才会发送动作。日志的 `control_input` 为 `centroid_tilt_feedback`，`physical_zero_uw_cm` 是标记中心坐标系中的球位置，`tgt` 是相对于启动时持位目标的五轴偏移，`marked_hold_deg` 记录标记时的持位目标。

在上述只读命令追加 `--roll-breakaway` 可预演单轴横向回正试验。它使用 C 标记时的腕滚转实测角作为水平参考，每拍读取腕滚转编码器，按本机空托阶跃估计的正反向起动间隙计算目标。它只写腕滚转，保留二维球距停止条件。试验限制目标距标记和启动时的持位目标均不超过 20 个编码器计数（1.76°），每拍最多变化 0.18°。日志的 `control_input` 为 `centroid_roll_breakaway`，`marked_home_deg` 保存标记时的实测角，`start_host_s` 可用于对齐同时采集的侧相机帧。

#### 九点视觉采样时微调并记录角度

让从臂保持调平姿态，从仓库根目录打开采样窗口。本轮续采使用同一个目录。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.vision_points --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00 \
  --session outputs/vision-points/20261126-round1
```

按屏幕提示摆球。在每个点的准备界面，四个方向键按上表微调，每次 1°。移开手和尺，待球在标点静止后按 **Enter** 采 30 帧。采完再按 **Enter** 确认保存，或输入 **r** 后按 **Enter** 返回该点重新微调。**q** 暂停，续采时跳过已保存的点。

每个点的 `sample.json` 都包含 30 帧各自的舵机实测角、目标角和回读时间，以及该点的实测中位数 `summary.median_actual_deg` 和末帧目标 `summary.last_goal_deg`。每帧时间取自相机读帧返回时，随后读取六个舵机。五轴使用 LeRobot 校准角，夹爪使用相对校准闭合端的舵机轴角，单位均为度。夹爪仅回读，方向键只控制腕俯仰和腕滚转。

#### 用五个新点验证九点校正

保持第二轮的相机安装和扇托装配，在持位姿态运行：

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.vision_points --validate-from outputs/vision-points/20261126-round2 \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00
```

依次重新摆放中心、左前、右前、左后、右后。前是扇尖方向，后是扇柄方向；四个斜向点沿宽度和长度分别量 2 cm。方向键和两次 Enter 的操作同上。默认输出到参考目录旁的 `20261126-round2-five`，暂停后用同一命令续采。五点完成后，`validation.json` 记录从九点拟合的矩阵、各点检出数、校正前后的坐标中位数及误差。统计按有检出的点等权汇总，同时列出有效点数。验证只做离线位置评估。

#### 用腕部相机观察校正后的球坐标

保持第二轮的腕部相机和扇托装配，在仓库根目录运行：

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.run_real --dry --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00 \
  --cam /dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0
```

`--dry --id my_follower` 自动加载 `hardware/my_follower_vision.json` 中经过五点验证的矩阵。先把球放在中心，再缓慢移向左后；终端每秒在同一行刷新一次，先显示校正坐标，再显示原始坐标，单位为厘米，朝左和朝柄分别对应两轴负方向。速度和模拟控制动作使用校正后的位置。按 Ctrl+C 结束；`logs/real_*_dry.npz` 保存 `raw_uw_cm`、`corrected_uw_cm` 和本次矩阵，漏检帧的两个坐标字段记为 NaN。可用 `--vision-calibration 路径/validation.json` 指定其他五点报告。

同一帧对照两种定位方法时，在上述命令末尾加 `--compare-centroid`。左列的「现有校正」用于计算模拟控制动作。右列的「球心定零」来自第二轮九点的图像球心单应映射，以该轮扇面中心的读数为基准，仅在映射后的 `w` 上减去 0.30417 cm。两列均为扇面上的 `(u,w)` 厘米坐标。沿左侧标线 A → B → C → B → A 移球，每次停稳并移开手后按 Enter 标记，最后按 Ctrl+C。日志中的 `centroid_uw_cm` 为定零前坐标，`centered_centroid_uw_cm` 为右列显示值，同时保存单应矩阵、带符号的 `centroid_w_offset_cm` 和标记时间 `marker_times_s`。

#### 在 dry 中比较实物 0 点定零前后的控制动作

手调后按 `q` 保持机械臂姿态。将球心摆到希望控制器维持的实物 0 点，运行上面的只读命令并加上 `--from-current --compare-centroid`。移开手，停稳至少 1 秒后第一次按 Enter，按 Ctrl+C 保存日志。程序取第一个标记前 1 秒内有效仿射校正坐标的中位数作为本次视觉零点，同时扣除横向和纵向偏移。重新调平、移动相机或更换托盘后，使用新采的标记日志。

下面的命令使用本机四点实测日志。新一轮请将文件名换为该轮采集的零点日志。

```bash
HF_HOME=/data/models/huggingface /data/work/venvs/so101-real-lerobot-061/bin/python \
  -m hardware.run_real --from-current --dry --id my_follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00 \
  --cam /dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0 \
  --compare-physical-zero logs/real_164204_dry.npz --compare-centroid \
  --seconds 2 --max-dev 2 --max-ball 6 --lost 1
```

`--compare-physical-zero` 仅供只读预演。终端每秒显示位置（cm）和两路腕俯仰目标偏移（°）。两路使用相同的检测和关节观测，各自处理动作历史、限幅、HOLD 和重启。`--compare-centroid` 可选，可同时查看球心映射。

日志的 `act`、`tgt` 和 `mode` 对应原控制器。实物定零分支记录 `physical_zero_uw_cm`、`physical_zero_act`、`physical_zero_tgt` 和 `physical_zero_mode`。两路的 `tgt` 都是五轴目标偏移（°），`mode=True` 表示正在等待球进入。逐帧的 `original_stop_reason` 和 `physical_zero_stop_reason` 记录触发 HOLD 的原因。零点来源、标记时间和坐标分别保存在 `physical_zero_reference`、`physical_zero_marker_s`、`physical_zero_cm`。

上述命令中将 `--compare-physical-zero` 换为 `--physical-zero`，即可让主控制器使用实物零点。`--dry` 可用于核对这一路的动作。真机试验使用 `--from-current --physical-zero <标记日志> --seconds 1 --max-dev 2 --max-ball 6 --lost 1`，省略 `--dry` 和 `--compare-centroid`。真机日志的 `control_input` 为 `physical_zero`，`physical_zero_uw_cm` 是控制输入的位置，`corrected_uw_cm` 保留定零前的仿射读数。

若要判断球何时越过中心，可在同一命令加上 `--observe-after 5 --record 6`。控制窗口为 1 秒（含最初等待识球的时间）。到时或首次触发 HOLD，机械臂保持最后目标，腕相机继续观察 5 秒。保留 `--dry` 即可只读预演完整流程。

日志的 `control_end_s` 给出切换时刻，`last_command_s` 给出最后一次发送动作的时刻（只读时为 NaN）。观察段的采样时刻、检测和五轴实测角分别在 `post_t`、`post_det`、`post_q` 中。`frame_s` 和 `post_frame_s` 是两段图像在主机上的接收时间，均相对同一次启动计时。

## Layout

| Folder | |
|---|---|
| `sim/` | MuJoCo env, parallel envs, PPO, training, eval, viewer |
| `perception/` | ball detector + estimator (trained in sim, used in sim and on the arm) |
| `hardware/` | real-arm loop and utilities (LeRobot `SOFollower`) |
| `assets/so101/` | arm + paddle + scene MJCF and meshes (see its README for sources and licenses) |
| `weights/` | pretrained controller and estimator |

## License

Code and weights: MIT. SO-101 model files: Apache-2.0 (TheRobotStudio). Paddle mesh: MIT. See `assets/so101/README.md`.

### Four-lobed fan tray

Use `SO101_TRAY=fan python -m sim.view_controller` for the 34.48 g fan tray and 2.75 g ball. The same setting works with the state and camera evaluation commands. See the [model dimensions and preview](assets/so101/README.md#four-lobed-fan-tray) and the [local reproduction plan (中文)](docs/superpowers/plans/2026-11-25-local-reproduction.md).
