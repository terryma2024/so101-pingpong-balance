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

当前验收在同一轮计算两项时长。球在中心停稳后轻推一次，球心必须先越出半径 20 mm，再由五轴 PPO 带动腕滚转和俯仰回中。球心距中心 ≤20 mm 的最长连续时长须 **大于 10 秒**，同时从推前中心停稳起，球在扇面上的连续时长须 **大于 60 秒**。刚好 10 秒或 60 秒均不通过，任何再次触碰都会截断该轮有效时段。腕视停止控制的径向阈值为 **80 mm**。下文早期实验保留采集时的标准。

本机的目标是在仿真和实物四瓣扇上，让球停稳后再受轻推，通过五轴连续控制带动扇面调平，使球回到中心并继续留住。策略每秒输出 30 次肩旋转、肩抬升、肘屈伸、腕俯仰、腕滚转五个目标增量。夹爪保持夹紧。真机记录提供装夹、起始五轴姿态、扇面坡度、接触参数以及腕视数据的收帧间隔和延迟。策略只读取可在真机上获得的球位、滤波球速、五轴关节状态及最近三拍动作。

在有 CUDA 和 MJWarp 的主机上，下面的配置从随机权重开始训练。112 个世界共享一份 PPO 网络，每次更新采集 3,584 个控制步。每个世界中的五轴都受位置舵机和物理动力学驱动。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m sim.train_controller \
  --fan-recovery --mjwarp-worlds 112 --recorded-camera --training-contact-speed world --name five-axis-ppo-fan-repro \
  --iters 450 --steps 32 --recovery-step-rad 0.009 --initial-std 0.18 \
  --lr 0.00025 --gamma 0.997 --lam 0.97 --save-every 25 --seed 4286
```

仿真用真值判定停稳和打分。球在中心 10 mm 内连续一秒，路径不足 2 mm，最后 0.2 秒的平均位移速率低于 2 mm/s 时才施加轻推。策略在训练和部署时都看不到推球时刻或方向。当前验收看单推越出 20 mm 后的最长连续回中时长，以及自推前停稳起的留球时长。原生评测还单列短时回中指标：观察推后至少 5 秒，球在结束时再次停稳，并通过球位和关节行程检查。评测中从放球起持续控制，全部起点都计入分母。加 `--start-settled` 可单独测量球已在扇面静置满一秒时的接管效果。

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

本机已完成五轴真机接管和轻推试验，受推后回中并持续 60 秒的验收仍在进行。试验结果见下文。标准五轴入口为 `hardware.run_real --from-current --controller weights/fan_recovery_5axis.pt`，动作幅度从权重读取，每轴每拍最大 0.009 rad。现场准备、相机和串口参数见下文“从本轮停球姿态启动动态平衡”。

#### 桌面倾角、同目标回位误差和扇面弧度

五轴 PPO 的基础训练覆盖 360° 随机推球方向、35–62 mm/s 的切向增速和相应纯滚动角速度的 50%–100%。球从中心半径 4 mm 内均匀放置，约 65% 的训练回合先保持姿态一秒，其余从放球起接管。各回合另抽取 0–4 拍控制延迟和两段实录腕视数据之一的起始帧。基础权重用两种实测就位姿态和两套接触模型，形成四组初始扇面坡度。前表的 45/64 对应该基础配置。

在上述条件上，`--fan-variations all` 让 112 个并行世界在各自重置时独立抽取以下三项，同时作用于该回合。PPO 仍然每拍输出五轴动作，只能通过球和关节的观测响应这些变化。

| 随机量 | 每个世界怎样变化 | 范围依据 |
|---|---|---|
| 桌面倾角 | 在机械臂底座的前后、左右方向各自均匀抽取 −0.25° 到 +0.25° 的倾角，叠加到该场原有重力方向。整回合固定，手腕转动时桌面方向保持固定。 | ±0.25° 是两个方向各自的上限。 |
| 同目标回位误差 | 从相同五轴保持目标下的五次编码器实读中整组抽样，扣去该组记录的平均姿态，再逐轴叠加半个编码器计数以内的均匀扰动。保持目标不变，将偏移施加到实际关节起姿和舵机静态平衡位置。 | 实读极差按肩旋转、肩抬升、肘、腕俯仰、腕滚转依次为 0、0.264°、0.088°、0、0.088°。额外 ±0.044° 为半计数建模假设。回位差在一次就位后固定，下一次就位重新抽取。 |
| 扇面弧度 | 等概率抽取朝随机方向的宽缓下陷、中心附近的局部上凸或局部下凹。将额外高度直接叠加到实际碰撞高度场上。局部凸凹的中心均匀分布于半径 25 mm 的圆内，高斯宽度为 12–24 mm。 | 额外峰值幅度 0.10–0.35 mm 是本轮对“微量”的取值。变形覆盖中央有效扇面，外侧 15 mm 平滑衔接四瓣边缘。精确弧度与凸凹位置尚未逐点实测。 |

五次回位的原始来源和共同目标可以从[实测回位清单](experiments/2026-12-02-retention/evaluation/poses.manifest.json.gz)核对。扇面和桌面的参数只用于物理仿真与评测记录。每个评测 JSON 的 `variation` 字段保存实际抽到的两轴倾角、五轴回位偏差、形状和尺寸。[随机化实现](sim/fan_variations.py)

用原五轴策略初始化动作网络，在三项随机化同时开启的环境上继续用 PPO 训练。以下命令采用相对扇面的球速计算滚阻。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m sim.train_controller \
  --fan-recovery --fan-variations all --mjwarp-worlds 112 --recorded-camera \
  --training-contact-speed tray --init-controller weights/fan_recovery_5axis.pt \
  --name fan-three-variations-s1 --iters 160 --steps 32 --recovery-step-rad 0.009 \
  --initial-std 0.10 --lr 0.00008 --gamma 0.997 --lam 0.97 --save-every 40 --seed 62041
```

在 `sim.eval_fan_recovery` 中指定 `--fan-variations tilt`、`return` 或 `surface` 可分别测试桌面、回位或曲面。`all` 同时启用三项，`none` 复现基础环境。评测默认读取权重中的配置。交互窗口也沿用该配置，传入 `--cases` 时采用该评测文件记录的场景。

本次共训练 160 次更新（573,440 个新增控制步）。每 40 次更新，在同一开发集（种子 29741）用 64 场已停稳单推比较严格回中数，第 40、80、120、160 次更新分别为 34、36、27、31 场。选定[三项随机化五轴权重](weights/fan_recovery_5axis_varied.pt)后才进行独立评测。该权重对应第 80 次更新，已在三项扰动下训练 286,720 步。

独立评测用原生 CPU MuJoCo，从已停稳状态接管，观察 15 秒。新旧策略逐场使用相同的起姿、接触模型、推球方向、速度和三项物理参数。下表为严格回中数，分母包括全部起点。

| 评测条件 | 基础权重 | 三项随机化权重 |
|---|---:|---:|
| 基础环境，种子 74681 | 43/64 | 46/64 |
| 只加桌面倾角，同种子 | 43/64 | 41/64 |
| 只加回位误差，同种子 | 42/64 | 47/64 |
| 只加扇面弧度，同种子 | 42/64 | 42/64 |
| 三项同时变化，同种子 | 38/64 | 37/64 |
| 三项同时变化，合计四组种子（74681、91681、108681、125681） | **142/256** | **144/256** |

四组种子中，两份权重各有 254/256 场全程留球并通过行程检查。严格回中方面，新权重有 43 场独自成功，基础权重有 41 场独自成功，整体差距很小。另用新权重从放球开始控制（三项全开，种子 74681），15 秒内有 37/64 场先停稳并受推，20/64 场完成回中。60 秒计划三推时有 29/64 场收到三推，21/64 场三次都成功回中。以上均为仿真结果。

交互窗口左上角显示当前世界的实际采样值，包括桌面前后与左右倾角、五轴回位偏差、扇面形变、起始姿态、接触模型、随机种子和控制延迟。定向下陷显示深度和方向，局部凸凹显示带符号的峰值高度、中心坐标和宽度。坐标 `u` 沿扇面宽度，`w` 沿扇柄指向扇尖。按 `N` 切换世界并刷新这些数值，按 `R` 复现当前世界，按 `1` 随机轻推。

用以下命令可以打开新权重的交互窗口，或复算第一组种子的三项联合评测。

```sh
.venv/bin/python -m sim.view_controller --controller weights/fan_recovery_5axis_varied.pt --start-settled --manual-push
.venv/bin/python -m sim.eval_fan_recovery weights/fan_recovery_5axis_varied.pt \
  outputs/fan-variations/holdout-new-all.json --split holdout --seed 74681 \
  --start-settled --fan-variations all --modes ppo
```

### 五轴真机接管与轻推记录（2026-12-09）

配平时保存五轴编码器实测角和各自带载持位目标。进入闭环时，以实测角作为关节观测零点，以持位目标作为寄存器起点，并用当次腕相机的扇面中心标记给球位定零。平衡策略在原有观测上增加已发出的五轴目标增量之和，每拍仍由 PPO 输出五轴连续动作。当前试验的五轴动作尺度为 0.006 rad/拍，虚拟目标范围相对配平姿态为 ±2.5°，寄存器行程相对接管时各轴持位目标限在 ±3°。夹爪保持夹持。

| 真机试验 | 在相机和编码器记录中观察到的结果 |
|---|---|
| 中心停稳后接管，无轻推 | 连续接管 89.9 秒，腕相机估计距中心最大 1.23 mm。该轮用于检查静止接管。 |
| 操作员轻推，原带载持位输出 | 第二次扰动后距中心约 60 mm，于 41.68 秒停止控制。 |
| 操作员轻推，加入五轴舵机换向补偿 | 球先偏离约 27 mm，约 16.6 秒经过 10 mm 中心区，随后越过另一侧。18.04 秒触发边界，侧视录像确认球滑落。 |
| 加入制动训练后的五轴 PPO | 首次轻推偏移峰值 22.2 mm。回到 10 mm 区内后，最长连续保持 12.84 秒。约第 36 秒再次出现手部扰动，36.80 秒腕视漏检触发停止，随后球滑落。 |
| 修正曝光变化后的连续跟踪，同一制动权重 | 五轴共接管 78.9 秒。侧相机拍到多次手部扰动，最长连续处于 10 mm 区内约 5.2 秒，第 79.01 秒越过 60 mm 边界。 |
| 球缘定位，同一制动权重，`logs/real_160015.npz` | 669 拍均取得球缘。球一度停在距中心约 45 mm 处；腕俯仰目标约 −1.1°，寄存器指令到达 −3° 限位时，编码器仅移动约 −0.2°。22.31 秒触发 60 mm 边界，现场确认球滑落。 |

最近一轮的侧视录像还可以独立核对扇面是否动作。以该轮第 1–4 秒的静止球作起点，按 200 mm 扇面外缘、印字和 40 mm 球重建。第 13–15 秒，侧视测得球移动约 43 mm，扇面向球所在一侧横向抬高约 1.3–1.5°，前后倾角变化约 −0.03° 到 +0.16°。同期编码器推算的横、纵倾角变化分别为 +1.38°、+0.17°。第 18.4–20 秒，侧视测得球距起点约 40 mm，横向抬高约 1.7–2.2°。两个时段的 21 帧和 16 帧中，球心相对各自静止位置的第 90 百分位波动均小于 0.4 像素。以上角度范围来自四种假定焦距和不同留出图像区域的结果，描述扇面相对接管初态的变化。局部扇面坡度和球的起滚角仍待实测。

腕相机在轻推前已报球距本轮标记中心 6.6 mm。按标记中心算，上述两个时段的距离分别是 45.7 和 32.9 mm；按轻推前球位算，位移分别是 51.7 和 39.4 mm。第一次停住时，两路相机对同一起点的位移读数相差约 9 mm，接近 10 mm 验收半径。该次侧视可核实扇面已倾斜、球仍停在外侧。重算三个时段可使用下列命令。[侧视复核程序](experiments/2026-12-09-handover/check_side_plateaus.py)

```bash
PYTHONPATH=.:experiments/2026-12-02-retention python experiments/2026-12-09-handover/check_side_plateaus.py \
  outputs/real-handover/trial-20261209-155939 logs/real_160015.npz outputs/real-handover/plateau-side-check.json
```

该轮之后，重新装载空扇，在工作姿态分别给五个编码器设置 +0.5°、−0.5°、+1.1°、−1.1° 和零偏移目标。47.1 秒内记录了 1,410 拍。相对本轮工作姿态，五轴实测偏移绝对值最大为 1.41°。腕俯仰在两个 1.1° 平台末段分别达到 +1.14° 和 −1.05°，从正目标反向时约前半秒仍停在正侧。测试结束后已回停放位并核对六个舵机卸力。原始数据见 `outputs/real-handover/empty-tracking-1.npz`。[五轴测量程序](experiments/2026-12-09-handover/measure_tracking.py)

已有的 ±3° 寄存器模式仍可按下文命令运行。测量使用的跟踪方式由 `--servo-register-limit 5` 显式启用，每个控制周期先回读五轴实测角和持位寄存器，再按模型给出的五轴目标逐轴补偿空程。该模式的寄存器步长上限为 0.18°/拍；PPO 接管时实测角超过本轮零位 ±3° 即停止发令。用空扇测量前半段拟合换向响应、留出 −1.1° 和回零两段，五轴预测角的均方根误差依次为 0.06°、0.23°、0.34°、0.16° 和 0.13°。这组数据反映本轮装夹和预载。

从三次真机实验的腕视录像重新拟合球缘，并用侧视录像选出手已离开的片段。每次用两段完整实验估计角度、球位和速度对滚动加速度的影响，用第三段验证。在 0.4 秒窗口上，三次留出的加速度误差中位数依次从 34.5、68.6、121.0 mm/s² 降至 23.8、42.9、85.6 mm/s²。其中最近一轮仅有 8 个满足速度条件的窗口。训练参数 `--measured-roll` 在近中心仿真中抽取这些实测范围；位置项也包含接触和视觉误差，扇面几何曲率尚未单独测量。[拟合和整段留出验证](experiments/2026-12-09-handover/fit_free_roll.py)

下一轮实物复测的候选五轴 PPO 保存在 `outputs/controller/real-handover-slope-s16/candidate-0300.pt`。策略可观测过去一秒的平均球位和五轴寄存器相对编码器的变化。带载局部仿真留出了 256 场，247 场在轻推前满足停稳判据，4 场受推后回到 10 mm 内并连续保持超过 60 秒，34 场留球到 75 秒。原生 MuJoCo 的独立 64 场中有 32 场留球到 65 秒，1 场通过其短时回中判据。该候选尚待上球验证，最近真机已核实的受推回中连续时长为 12.84 秒。评测见 `outputs/real-handover/contact-s16-300-holdout.json` 和 `outputs/real-handover/contact-s16-300-mujoco.json`。

同一批 64 个原生 MuJoCo 留出场景又做了 75 秒单推评测（种子 29184，含桌面倾角、重复回位误差和扇面形变）。球在 10 mm 内停稳后受推，先越过 10 mm，随后连续回到半径内超过 60 秒并留球到评测末尾，才计为通过。连续时长按首末两个采样时刻的差计算。全五轴 PPO 通过 3/64，推后冻结腕滚转通过 0/64，冻结腕俯仰通过 2/64，冻结双腕通过 1/64，五轴固定通过 1/64。种子 29245 的球偏离到 11.9 mm 后，全五轴连续回中 74.0 秒，双腕冻结时越界后进中心的采样数为 0。该场景单独冻结腕俯仰仍通过。[原生评测入口](sim/eval_fan_recovery.py)

另从 S16 权重继续训练 3,932,160 个控制步得到 S17，保留五轴连续输出，去掉卡球时按指令坡度持续给分的奖励。在同批 256 个带载局部仿真场景中（种子 48672），S16 有 249 场推前停稳，8 场连续回中超过 60 秒；S17 有 248 场推前停稳，12 场通过。在上述原生 MuJoCo 中 S17 通过 2/64，带载日志回放中指令达到 ±5° 行程的边界。实物复测仍选 S16，S17 留作对照。

还可以用 `replay_plateau.py --require-both-rests --horizon 75` 检查从实测卡球位置出发的行为。种子 24693 的 384 个模型中有 170 个能同时复现两处静止状态。从第一、第二个位置分别出发，S16 回中超过 60 秒的场数为 4 和 3，S17 为 6 和 4；两处分别留球至 75 秒的场数，S16 为 118 和 139，S17 为 72 和 108。这项复算从球已偏离中心时开始。实物单推时长仍以本轮真机日志和同步侧视录像为准。[卡球位置复算](experiments/2026-12-09-handover/replay_plateau.py)

空扇回转测量记录了各轴负载下的寄存器目标与实际角度。拟合时留出两次中等幅度换向，五轴留出轨迹的角度均方根误差依次为 0.09°、0.26°、0.26°、0.16°、0.10°。本机用[五轴制动权重](weights/fan_handover_braking_5axis.pt)接管，加载[带载标定](hardware/my_follower_loaded_play.json)。真机可用 `--centroid-ppo --physical-zero <本轮中心日志> --servo-play hardware/my_follower_loaded_play.json` 对五轴策略输出做舵机换算。每次重新装夹、配平后，应重新记录中心。加 `--mark-push` 可以记录松手后的按键时间，并与侧相机帧的主机时间对齐。腕相机首次测得球心越出 20 mm 后，从重新进圈的首帧开始计时。真机窗口每 5 秒显示本段和最长连续回中时长。用侧视录像核对最后接触时刻后，可将该时刻和轻推开始时刻传给 `python -m hardware.handover_score`，按真实腕相机帧统计区间。[真机采集入口](experiments/2026-12-09-handover/record_trial.py) · [舵机标定](experiments/2026-12-09-handover/fit_play.py)

单推复核以侧视录像中手指离开球的时刻作为 `--release-s`。若后来又碰到球，用 `--next-contact-s` 截断本次计时。腕相机在松手后先看到球心距中心大于 20 mm，再从距离小于或等于 20 mm 的首个有效帧开始累计。实时窗口和离线复算采用同一套连续时长逻辑，重复帧不增加时长，漏检或相邻帧相隔超过 250 ms 会中断计时。新采集的定时日志通过逐拍 `command_sent` 记录五轴指令是否已经发出，复算时仅计入发令帧。早期日志可通过末次发令时刻和控制模式核对。[单推时长复算](hardware/handover_score.py)

腕相机贴近扇面，手指接近会改变可见橙色区域的形状。一次轻推前，低分辨率色块的重心给出了约 14 mm 的虚假位移。可选的 `--sphere-camera` 路径在 640×480 图像上从可见球缘拟合圆，并用球心和表观半径换算到扇面坐标。配平后运行 `python -m hardware.mark_wrist_sphere <中心日志> <本轮球轮廓.json>`，然后把同一个中心日志和球轮廓文件传给真机入口。九个标点用于拟合，另外四个斜向标点的误差约为 3–13 mm。每次验收同时核对独立侧视录像；日志中的毫米值是相对本轮实物标点的腕视估计。球缘短暂不完整时，以最后一帧可靠圆的位置为起点，用仍可见的橙色球块位移更新位置，最多 0.4 秒、12 mm，表观半径变化须在 ±15% 内。每拍的观测来源保存在 `sphere_source`。两种观测都失效时保持上一舵机目标，`--lost 4` 在连续四拍仍未检出时终止接管。[腕视定位](perception/wrist_sphere.py) · [标点复算](experiments/2026-12-09-handover/fit_wrist_sphere.py)

制动策略从上述真机试过的五轴 PPO 继续训练。局部滚动模型使用实测五轴换向响应、静止腕视噪声与帧间重复，球的滚动阻力和扇面坡度仍含建模假设。第 180 次更新权重来自 2,211,840 个新增 PPO 控制步。在 256 个独立随机场景中，174 场在离开 10 mm 中心区后返回并连续保持超过 60 秒，255 场留球至 75 秒。使用另一组坡度、接触和舵机模型的原生 MuJoCo 65 秒独立评测，64 场中 39 场留球，1 场通过该评测的回中判据。真实持球时间须由真机关节日志、腕视轨迹和侧视录像确认。[局部物理模型](sim/handover_roll.py) · [训练与评测](experiments/2026-12-09-handover/train_braking.py)

### 2026-12-10 单推复测

S16 使用上一日的带载换向标定，每拍输出五轴动作。两轮分别重新配平、记录球心零点并做了 5 秒只读预演。第一轮手指靠近球时，腕视橙色轮廓连到手指，第 8.69 秒发出最后一条指令，侧视约第 9.0 秒才见手离开，随后落球。球缘拟合现会在常规轮廓拟合失败时，用较亮的橙色像素重新拟合圆。回放第一轮第 7.30–8.83 秒的 24 个不同腕视帧均能定位球缘，推前的误报越界消失。原始录像和控制记录为 `logs/real_154254.mp4`、`logs/real_154306.npz`。[球缘拟合](perception/wrist_sphere.py)

第二轮沿用 S16 和相同的行程限制。761 拍全部由球缘定位。手搭在球上的第 8.4–9.9 秒，球心偏离不足 2 mm，两个腕编码器保持原读数。腕滚转在第 10.32 秒首次测到 0.18° 偏移，腕俯仰在第 12.42 秒首次测到一个编码器计数的偏移。第 12 秒侧视重建距推前球位 22.8 mm，腕视测得 21.4 mm。侧视确认松手后，腕视统计的连续回中时长为 0 秒。第 25.38 秒腕视估计距中心约 62 mm，触及 60 mm 保护线。原始记录为 `logs/real_154738.npz` 和 `outputs/real-handover/trial-20261210-154700/`。此前真机单推最长连续回中仍为 12.84 秒。

独立原生 MuJoCo 的另一组 64 场单推（种子 67421，三项物理变化全开，75 秒）中，S16 有 1 场连续回中超过 60 秒。曾在真机保持 12.84 秒的五轴制动策略有 2 场通过。其中种子 67450 偏离至 30.5 mm 后连续回中 73.33 秒。对同一推球分别冻结腕俯仰、腕滚转、双腕或全部五轴，四组均越出 10 mm，四组推后最长连续回中均为 0 秒。[五轴制动权重](weights/fan_handover_braking_5axis.pt) · [逐场对照](outputs/real-handover/onsite-20261210-153421/s3-case-67450.json)

S20 当时的带载训练使用 `--single-push --long-credit`。当时该模式按球的真实位置核对推前 1 秒的停稳轨迹，每个回合只推一次，球越过半径后从首次回到 10 mm 内的采样开始计时，任何再次越界都会中断计时。30 Hz 下连续 1,802 个区内采样才超过 60 秒。训练时长上限为每回合 75 秒。S20 在第二轮带球数据更新的舵机模型上训练 8,110,080 步，同一局部开发集 192 场中，11 个检查点最好有 7 场满足单推验收，S16 为 8 场。[训练入口](experiments/2026-12-09-handover/train_braking.py)

第三轮换回五轴制动策略，使用腕相机闭环，移到机械臂旁的斜俯视相机同步录像。前 15 秒球心保持在推前零点 0.5 mm 内。第一次轻推后，腕视在第 18.34 秒测得越过 10 mm，第 19.45–20.33 秒回到区内，连续保持 **0.88 秒**。截至约第 35.71 秒手再次靠近球，推后偏离最大 38.6 mm。操作员确认中途再次碰球，后续回中均排除。整轮运行满 100 秒，结束后已归位卸力。[单推计时](outputs/real-handover/trial-20261210-160315/dwell.json)

第 27–34 秒腕视距中心的中位数为 32.2 mm。腕俯仰目标为 −1.06°，相对保持位的寄存器指令达到 −3.00°，编码器相对推前仅移动 −0.53°。斜俯视使用新画面拟合扇缘并以推前球位为零，10 组焦距和轮廓尺度假设给出的同期距离中位数为 30.3–34.9 mm。首次越界和回中时，两台相机也分别测到超过 10 mm 和低于 10 mm 的位移。该辅视范围反映模型选择的影响，绝对扇心坐标仍需独立标定。[斜俯视复核](outputs/real-handover/onsite-20261210-153421/trial3-oblique.json)

第四轮使用 S20 五轴 PPO。腕视在第 13.91 秒测到单推越出 10 mm，随后到触发停止均未回到该区域。全部 638 拍定位到球缘。第 21.24 秒发出最后一条指令，腕视随后测到 63.7 mm，现场确认球自行滚落。该轮采用当时的 60 mm 停止半径。后续真机、局部训练和原生 MuJoCo 改为径向 **80 mm** 停止，当时的回中半径为 10 mm。[第四轮计时](outputs/real-handover/trial-20261210-210248/dwell.json)

第五轮沿用 S20 并将停止半径设为 80 mm。球在第 13.69 秒超过 60 mm，控制仍持续约 38 秒；腕视达到 80.23 mm 后停止。松手后最长连续回中 0.49 秒，斜俯视按扇面印字逐帧修正扇面姿态后测得约 0.50 秒。[第五轮计时](outputs/real-handover/trial-20261210-211017/dwell.json)

第六轮当时以 10 mm 半径计分，使用带腕相机投影误差训练的五轴 PPO。录像起始时球已在中心停稳，以接管时刻为保守起点，侧视至少确认持续留球 85.2 秒，松手后至少留球 74.5 秒。单推后腕视最长连续回中 0.88 秒，侧视四种投影假设测得 0.75–0.85 秒。该轮留球通过，连续回中尚未通过。相同权重在原生 MuJoCo 种子 67450 中单推后越出至 36.98 mm，连续回中 15.43 秒，留球 75 秒。分别冻结腕俯仰、腕滚转或双腕后，球都留在扇面 75 秒，各组连续回中均为零。[第六轮计时](outputs/real-handover/trial-20261210-211903/dwell.json) · [仿真同场对照](outputs/real-handover/onsite-20261210-153421/s21-0060-verified-goal.json)

改用 20 mm 半径后，重算第六轮同一次轻推，腕视最长连续回中 **3.32 秒**，从推前停稳起留球至少 **85.2 秒**。同一权重在上述原生 MuJoCo 场景中最长连续回中 60.03 秒，留球 75 秒。分别冻结腕滚转、双腕或五轴时均未回中，单独冻结俯仰时连续回中 72.73 秒。[第六轮 20 mm 计时](outputs/real-handover/trial-20261210-211903/dwell-20mm.json) · [20 mm 仿真对照](outputs/real-handover/onsite-20261210-153421/s21-0060-20mm-case.json)

第七轮使用 S22 五轴 PPO，现场确认只轻推一次。录像从接管前 84.11 秒已确认球在中心停稳。腕视最长连续回中 **1.28 秒**，斜俯视四种几何假设为 2.10–2.20 秒。球从推前停稳起至少留在扇面 **110.33 秒**，其中松手后为 **15.58 秒**。腕视在第 25.11 秒达到 80.56 mm，停止发令，球约在第 26.4 秒滚落。相同权重在 64 个原生 MuJoCo 场景中有 9 场同时通过两项标准，这 9 场中有 7 场在单独冻结腕滚转或单独冻结腕俯仰时均失去通过资格。[第七轮计时](outputs/real-handover/trial-20261210-213527/dwell-20mm.json) · [原生评测](outputs/real-handover/onsite-20261210-153421/s22-0180-native-20mm.json) · [冻结关节的同场复测](outputs/real-handover/onsite-20261210-153421/s22-0180-native-20mm-wrist-checks.json)

第八轮候选从 S22 按 20 mm 半径继续训练 7,864,320 个控制步。局部模型抽样五次真机记录中的配平负载偏差和松手状态，其中第七轮开始自由滚动时距中心约 21 mm。原生 MuJoCo 64 场中 11 场同时通过两项验收。用同场景分别冻结腕滚转和腕俯仰后，各通过 1 场和 5 场。按实测松手速度 20.0–53.6 mm/s 的局部模型复测，新候选通过 92/512，第七轮候选通过 94/512。[候选训练记录](outputs/real-handover/onsite-20261210-153421/train-s23.log) · [原生仿真](outputs/real-handover/onsite-20261210-153421/s23-0160-native-20mm.json) · [现场推速复测](outputs/real-handover/onsite-20261210-153421/s23-measured-speed-holdout.json)

第八轮现场确认只有一次轻推。腕相机在第 8.25 秒测到球越出 20 mm，约第 11 秒回中，最长连续 **0.26 秒**。斜俯视独立测得 **0.25 秒**。从首次拍到中心停稳起连续留球至少 **22.85 秒**，其中松手后为 **5.31 秒**。第 12.15 秒腕视测到 88.05 mm 并停止控制，侧视随后拍到球滚落，机械臂已归位卸力。[第八轮计时](outputs/real-handover/trial-20261210-214710/dwell-20mm.json)

第八轮还留作滚动模型的独立检验。给定实测关节轨迹，用局部训练模型的中间参数预测 0.6 秒后的球位，16 个滑动窗口的终点误差中位数为 15.0 mm，另五轮拟合的参数为 15.0 mm。直接用斜俯视校正腕相机，在第八轮录像上将两者的球位差中位数从 12.7 mm 降到 3.0 mm，但在旧标尺上四个独立斜向点的误差都增大，因此实物仍使用原标定。[制动预测](outputs/real-handover/onsite-20261210-153421/braking-forecast-holdout.json) · [两路相机对照](outputs/real-handover/onsite-20261210-153421/wrist-map-blind-transfers.json) · [实物标点复核](outputs/real-handover/onsite-20261210-153421/wrist-transfer-marker-check.json)

12 月 10 日在当晚装配上用尺重新摆放中心、向右 20 mm、向扇尖 20 mm。每个点两台相机均检出 18/18 帧。原腕视对两个 20 mm 位移分别测得 16.90 mm、32.89 mm。以标尺修正两个轴的换算后，回放第六轮的连续回中为 3.81 秒，同样由标尺校正的斜俯视测得 3.76 秒。第八轮腕视为 0.31 秒，斜俯视为 0.25 秒。新配置可通过 `hardware.mark_wrist_sphere --metric <标尺换算文件>` 记录每轮配平后的实物零点。20 mm 回中半径和 80 mm 停止半径共用同一套物理坐标。[三点标尺数据](outputs/real-handover/ruler-20261210-215526/ruler-check.json) · [六轮双相机回放](outputs/real-handover/ruler-20261210-215526/ruler-replay.json) · [腕相机换算](outputs/real-handover/ruler-20261210-215526/wrist-ruler-metric.json)

第九轮沿用第八轮的 S23 权重，使用新的标尺换算。球在第 13.56 秒越出 20 mm。第 37–65.6 秒球心相对中心的中位位置为向右 20.1 mm、向扇尖 64.2 mm。其间腕俯仰实测相对初始位保持 +0.44°，腕滚转继续变化。按扇面印字复原，扇尖相对推前仅抬高 0.43–0.63°。第 66.25 秒附近发生第二次触碰，截断此前，连续回中 0 秒，留球下界 118.50 秒（松手后 54.99 秒）。结束后已归位卸力。[第九轮计时](outputs/real-handover/trial-20261210-221015/dwell-20mm.json) · [腕视和侧视](outputs/real-handover/trial-20261210-221015/ruler-cross-check.json) · [扇尖姿态和关节记录](outputs/real-handover/trial-20261210-221015/plateau-tilt.json)

针对第九轮扇尖停球，S24 五轴 PPO 在训练中加入带载停球初态，并按实际腕俯仰朝回中方向的运动给过渡奖励。把第九轮记录的停球观测输入网络，旧策略的腕俯仰平衡目标为 +0.47°，S24 第 80 次更新为 −0.99°（负向抬尖）。两组留出动力学参数中有 479 个能复现旧策略在扇尖静止至少 5 秒。新策略在其中 279 个回到 20 mm 内并连续保持超过 10 秒，冻结腕俯仰为 0 个，旧策略为 0 个。另从中心停稳开始的局部模型完整单推测试，两种策略都在 768 场中通过 120 场。S24 在独立原生 MuJoCo 验收中通过 11/64；种子 67451 偏离 36.48 mm 后连续回中 21.83 秒，留球 75 秒，分别冻结腕滚转或腕俯仰后连续回中均为 0 秒。[原生 MuJoCo 复核](outputs/real-handover/onsite-20261210-153421/s24-0080-native-20mm.json) [扇尖复现和单推对照](outputs/real-handover/onsite-20261210-153421/s24-tip-holdout.json)

第十轮使用 S24，第 13.88 秒松手，现场确认全程只轻推一次。球从扇柄一侧回到中心，第 17.23–21.88 秒连续处于 20 mm 内，腕视为 4.65 秒，独立侧视为 4.51 秒。从中心停稳起留球至少 91.28 秒，松手后至少 11.73 秒。球随后在圈内向扇柄加速。第 21.4–21.8 秒侧视估计扇尖相对推前抬高 0.58–1.07°，腕俯仰与肩俯仰的实测变化共同影响扇面倾角。这轮没有复现第九轮的扇尖停球。触发 80 mm 停止线后已归位卸力。[计时](outputs/real-handover/trial-20261210-222141/dwell-20mm.json) · [双相机回中区间](outputs/real-handover/trial-20261210-222141/ruler-cross-check.json) · [侧视扇面倾角](outputs/real-handover/trial-20261210-222141/center-departure-tilt.json)

用第十轮回中早段的位置、速度、五轴寄存器与编码器历史初始化局部仿真后，S25 接续训练了 3,932,160 步。独立原生 MuJoCo 的 64 个完整单推中，S24 通过 11 个，S25 通过 14 个。另用带载局部模型的两批留出参数做配对比较，完整单推通过数分别为 203/1024 和 191/1024。在能重现第九轮扇尖停球的 622 个场景中，回中并连续保持超过 10 秒的数量分别为 358 和 286。第十轮圈内的状态单独起算，连续保持超过 10 秒为 709/1024 和 712/1024。综合这些差异，扇尖方向的下一次实物复核沿用 S24。[带载模型配对对照](outputs/real-handover/onsite-20261210-153421/s25-center-holdout.json) · [S25 原生 MuJoCo](outputs/real-handover/onsite-20261210-153421/s25-0080-native-20mm.json) · [肩俯仰寄存器回放](outputs/real-handover/onsite-20261210-153421/shoulder-release-holdout.json)

离线计分可用 `python -m hardware.handover_score LOG SIDE_TIMES --push-s T1 --release-s T2 --settled-s T0 --last-on-tray-s T3`。四个时刻均以接管日志的主机时钟起点为零。根据连续的侧视录像标出中心停稳、开始轻推、最后接触和最后一次可确认球仍在扇面的时刻。有第二次接触时加 `--next-contact-s`。若录像开始时球已经停稳，可用已确认的首个停稳帧给出留球时长下界。`passed_from_settled` 是当前验收结果。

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

把球轻放在实物中心附近，松手、手移开后按 Enter。窗口持续观察，可按 Esc 结束。记录包含按键前最多 10 秒的画面，之后按 30 秒分段保存双视角 MJPEG 和逐帧时间戳。腕视坐标单位为 mm，侧视坐标为像素。用侧视核对手离球与首次离面的时刻，两者之差就是留存时间；结束时球仍在扇面则报告已观察到的下限。程序单独记录腕视首次达到径向 80 mm 的时刻。固定持位对照全程只读。

同一起点的真球主动试验使用上述命令加 `--mode brake`，并指定新的采集目录。窗口标题显示“速度反馈制动”。将球轻放在中心附近，手离开后按 Enter，程序复核起始腕位并启用制动。球保持静止时双腕继续持位。检测到运动后，程序按腕相机估计的球速和实测执行延迟计算目标，每个控制周期最多调整 2 个计数。触及 80 mm、任一相机丢失球心或控制周期超时时停止追加指令，继续录像。比较两种模式时使用相近的实测起点与初速，分别记录手离球、首次发令和离面时刻。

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
--tilt-feedback --physical-zero "$center_file" --dry --seconds 3 --observe-after 1 --max-dev 2 --max-ball 8 --lost 1
```

该模式用腕相机球心相对标记位置及其速度计算肘部和腕滚转的目标角。目标相对标记时的持位角最多偏移 1.8°，每个控制周期最多变化 0.18°。有效球心到实物标记中心的二维距离达到 80 mm、控制中丢球或摄像头超过 250 ms 没有新帧时，控制停止。试验时让出运动范围，移除 `--dry` 后程序才会发送动作。日志的 `control_input` 为 `centroid_tilt_feedback`，`physical_zero_uw_cm` 是标记中心坐标系中的球位置，`tgt` 是相对于启动时持位目标的五轴偏移，`marked_hold_deg` 记录标记时的持位目标。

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
  --seconds 2 --max-dev 2 --max-ball 8 --lost 1
```

`--compare-physical-zero` 仅供只读预演。终端每秒显示位置（cm）和两路腕俯仰目标偏移（°）。两路使用相同的检测和关节观测，各自处理动作历史、限幅、HOLD 和重启。`--compare-centroid` 可选，可同时查看球心映射。

日志的 `act`、`tgt` 和 `mode` 对应原控制器。实物定零分支记录 `physical_zero_uw_cm`、`physical_zero_act`、`physical_zero_tgt` 和 `physical_zero_mode`。两路的 `tgt` 都是五轴目标偏移（°），`mode=True` 表示正在等待球进入。逐帧的 `original_stop_reason` 和 `physical_zero_stop_reason` 记录触发 HOLD 的原因。零点来源、标记时间和坐标分别保存在 `physical_zero_reference`、`physical_zero_marker_s`、`physical_zero_cm`。

上述命令中将 `--compare-physical-zero` 换为 `--physical-zero`，即可让主控制器使用实物零点。`--dry` 可用于核对这一路的动作。真机试验使用 `--from-current --physical-zero <标记日志> --seconds 1 --max-dev 2 --max-ball 8 --lost 1`，省略 `--dry` 和 `--compare-centroid`。真机日志的 `control_input` 为 `physical_zero`，`physical_zero_uw_cm` 是控制输入的位置，`corrected_uw_cm` 保留定零前的仿射读数。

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
