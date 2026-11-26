# SO-101 乒乓球平衡实验本地复现计划

最终目标是在自己的 SO-101 Follower 上，用腕部相机让球保持平衡。先做第 1、2 节以保留发布基线，再按下面的真机适配顺序推进。第 3 节的训练按测量结果选做，第 4 节提供硬件命令。命令均从仓库根目录运行。

## 当前托盘与真机检测（2026-11-26）

最终托盘选用四瓣扇。扇子 34.48 g，与 2.75 g 的球合计 37.23 g。扇面最大直径 200 mm，瓣间凹口半径 90 mm，面厚 1.71 mm。柄厚 5.94 mm、宽 24.56 mm、总长 46.42 mm。上一把 185.08 g 的球拍作为历史对照。

模型见 [MuJoCo 扇托盘](../../../assets/so101/fan_tray.xml) 和 [正面渲染](../../../assets/so101/fan_tray_preview.png)。四瓣对称，轮廓以 96 个点采样，碰撞面划为 11 个凸片。绿色描线按平面印刷处理。模型假设柄与面重叠 28 mm，夹在外露柄段中点，文字面朝球。刚性扇面的重心、惯量按统一有效密度估计。实机需补测夹持位置、重心、扇面挠度和滚动阻力。

从仓库根目录运行以下命令。状态控制器和视觉估计器均沿用 8 cm 输入单位。原始球拍基线沿用默认设置。
```bash
SO101_TRAY=fan python -m sim.view_controller
SO101_TRAY=fan python -m sim.eval_policy --episodes 1 --latency 0 --workers 1
SO101_TRAY=fan python -m perception.estimator --eval weights/estimator.pt --episodes 1 --latency 0 --workers 1
```

用发布权重完成零额外延迟的单回合冒烟测试。球状态闭环运行 300 步，结束时球距中心 18.7 mm。模拟相机闭环运行 300 步，结束距离 34.1 mm，两轴位置估计误差分别为 0.32 cm、3.82 cm。每种模式仅 1 次，真实腕部内参和扇面摩擦仍待标定。

本机腕部相机通过 /dev/video0 实际采集 45 帧，640 × 480 YUYV，请求 30 fps，采集工具报告约 22.55 fps。从臂连接 /dev/ttyACM0，六轴握手成功，机内校准与已保存的 my_follower 一致。USB 设备编号可能随插拔变化。1 Mbps 下连续读取 1091 轮，3 号舵机一次无响应，其余五轴无缺读。随后确认了五轴 LeRobot 0° 对应的 L 形姿态，并恢复到本次操作前读出的折叠位。夹爪全程保持原状态。

## 首把球拍与套件硬件记录（2026-11-26）

| 项目 | 本机参数 | 依据 |
|---|---|---|
| 球拍、乒乓球 | 球拍 185.08 g，球 2.75 g，合计 187.83 g | 用户分别称重。仓库模型分别为 90 g、2.70 g。|
| 幻尔 SO-ARM101 | PLA。从臂 111 × 173 × 532 mm，704 g，HX-30HM × 6。主臂 111 × 239 × 525 mm，697 g，HX-10HM × 6 | 图 1 产品参数 |
| 控制器及供电 | BusLinker V3.0 舵机调试板，12 V / 5 A，DC 5.5 × 2.5 mm | 图 1 产品参数 |
| 相机配置及支架 | 套件列出 30 万像素 480p、200 万像素 1080p 两种广角相机。独立拍摄支架尺寸 166 × 258 × 527 mm，质量 1178 g | 图 1 产品参数。腕部实际使用下行型号 |
| 腕部摄像头 | GC0308，30 万像素，640 × 480，光圈 F2.0，焦距 1.7 mm，视场角标称 120°（图中未注明方向），标称畸变 −83%，尺寸 30 × 27 × 25 mm | 用户指定的图 2。模组和腕部安装件的实重待测 |

幻尔给这款 704 g 从臂标出的最大末端负载约为 200 g。按此标称值，拍和球合计占约 94%，相差约 12 g。厂家未在选型指南中给出负载测试的重心、姿态、动作速度或腕部相机计重口径。HX-30HM 的 30 kgf·cm 是 11.1 V 下的单关节堵转扭矩，持续工作能力需结合负载姿态和温升评估。[幻尔整机选型指南](https://www.hiwonder.com/blogs/news/product-selection-so-arm101) · [幻尔舵机规格，§1.4.2](https://wiki.hiwonder.com/projects/LeRobot/en/latest/docs/1_SO_ARM101_Open_Source_6_Axis_Robotic_Arm_User_Manual.html)

1. 先称随腕运动的相机、支架及额外夹具，记录各自安装位置。把球拍横放在细圆杆上找平衡点，标出重心。按实际夹持深度摆成水平姿态，从侧面量腕俯仰轴到重心的水平距离。比如相距 15 cm 时，球拍单独贡献约 0.27 N·m 静态力矩。肩、肘还承受下游连杆的重量。
2. 在本机模型副本将球拍和球的质量分别设为 0.18508 kg 和 0.00275 kg。按实测夹持位置和重心更新球拍惯性参数。以 640 × 480 采棋盘格标定广角镜头，用拍心和拍缘的已知点检查重投影误差。规格表中的 120° 不能直接作为 MuJoCo 的垂直视场角，−83% 也不能直接用作 OpenCV 畸变系数。
3. 确认附加载荷和驱动适配后，固定底座，在拍下设置软支撑，在实验预定的收臂水平姿态先无球短时持拍。若出现持续下垂、夹柄滑动、振荡或温度快速上升，托住机械臂后卸载并改用轻拍。静态稳定后再做无球小角度往返，记录目标角、实际角及温度，核对跟踪和回位后再放球。若额外装件使总负载超过厂家口径，优先减重。

## 针对本机的 Real2Sim 与 Sim2Real

| 顺序 | 操作与产物 | 进入下一步的依据 |
|---|---|---|
| 1. 固定装配 | 标记夹拍深度，拍下腕部支架、夹爪和球拍的相对位置。记录拍宽、厚、质量、重心距夹持点、拍心距夹持点及球径。完成本机舵机校准和水平 home。 | 重装后拍心位置和拍面水平可重复，持拍时无滑动。 |
| 2. 采集视觉对照 | 在拍心及沿拍宽 u、沿拍长 w 的 ±2、±4 cm 定点放球，固定球时避开遮挡。同步记录点位、实际使用的分辨率、腕部画面与 dry 日志。采空拍、手入镜以及两种实际光照。单留一组重复摆放或另一时段录像用于验收。 | 用保留录像分轴检查方向、厘米误差和漏检，用无球片段统计误触发。 |
| 3. 对齐仿真 | 在本机模型副本修改 wrist 相机和 paddle 的安装位姿、碰撞面、质量与重心。以同一组点的球心像素、斑块半径和夹爪轮廓核对。换镜头时用实际工作分辨率的多视角棋盘格标定内参和畸变，再用已知几何点确定相机相对夹爪的位姿。真机去畸变或裁剪后同步更新仿真投影。 | 中心及两轴的点都吻合。以实测重装和光照变化为基础，围绕校准值设随机化范围。 |
| 4. 对齐动力学 | 无球持拍运行 hardware.measure_latency，取多次关节和图像的 10%、50% 响应，与仿真同幅阶跃比较。用固定外部视角和尺度参照记录已知小倾角下的双向滚动，留出另一角度核验。 | 关节响应、静态下垂、球滚动方向及位移随时间的变化可在仿真重复试验范围内重现。拟合额外延迟时扣除仿真已有的响应；若相机独有滞后明显，单独模拟旧帧。 |
| 5. 决定训练范围 | 先在本机仿真测试发布控制器的球状态输入，再测相机闭环。若只有视觉退化，修改检测或用本机几何重采估计器数据，指定新的 --name；若真实球状态输入下控制也退化，再按实测舵机、延迟和感知误差重训 PPO。 | 同一批保留点位和仿真种子上验证改动，并保留原权重作对照。 |
| 6. 上机验证 | 依次做 dry 视觉检查、无球小动作检查、--tilt-test 方向检查、拍心放球闭环。保存视频、日志、装配参数和权重版本。 | 建议在固定条件下独立放球 10 次，记录成功数、时长和失败原因，再改变一个环境条件复测。 |

实施前检查三个容易遗漏的假设：

- `hardware/run_real.py` 在启动和倾斜测试中都以归一化图像横坐标接近 +0.2 判断球在拍上。应从真机正负样本验证位置窗口。半径修正 `--r-corr` 的默认值 1.1 来自作者设备；用成对真机/仿真点位估算比例。
- `perception/estimator.py` 的采样与评测写入了 −90° 夹拍角；使用不同角度时同步调整两处、控制器仿真和倾斜测试参考方向。更换拍面尺寸时分别定义实际可用边界与旧权重的 8 cm 长度单位，同步核对位置归一化、FdVel、厘米日志和停止阈值。
- 默认 30 Hz，PPO 的 0–4 帧随机延迟作用于动作队列。真机日志按控制周期记录最新画面，精确测新帧率、掉帧与帧龄需在采集线程记录逐帧时间戳。

## 1. 固定实验环境

- [ ] 记录版本。当前检出的提交为 `a2e6f88`，已有 `weights/controller.pt` 和 `weights/estimator.pt`。下面的命令记录完整提交号和权重摘要。
- [ ] 创建 Python 3.12 环境。锁文件含官方 PyPI 下载地址，先导出锁定版本和哈希，再从清华源安装。若某项缺失，核实后仅从官方源取得该项对应的锁定文件。

```bash
mkdir -p outputs/repro
git rev-parse HEAD > outputs/repro/commit.txt
sha256sum weights/*.pt > outputs/repro/weights.sha256
uv venv --python 3.12
source .venv/bin/activate
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
uv export --frozen --no-emit-project --format requirements-txt -o outputs/repro/sim-requirements.txt >/dev/null
uv pip sync --require-hashes outputs/repro/sim-requirements.txt
python -c 'import cv2, mujoco, torch; print(mujoco.__version__, torch.__version__, torch.cuda.is_available())'
```

预期 MuJoCo 为 3.17.0。计划在 GPU 上重训时，先确认最后一项为 True。后续均使用已激活环境的 python。

## 2. 用发布权重建立基准

- [ ] 各用一个回合验证状态评测、相机离屏渲染和权重加载。单回合能正常结束并输出统计即可。有图形桌面可额外运行 `python -m sim.view_controller --rand` 观察动作。
- [ ] 保持默认随机种子和扰动设置，执行正式评测并保存结果。

```bash
python -m sim.eval_policy --latency 0 --episodes 1 --workers 1
python -m perception.estimator --eval weights/estimator.pt --latency 0 --workers 1 --servo-rand --episodes 1

python -m sim.eval_policy --episodes 40 --json outputs/repro/state.json | tee outputs/repro/state.txt
python -m perception.estimator --eval weights/estimator.pt --latency 0,2,4 --workers 4 --servo-rand --episodes 40 | tee outputs/repro/camera.txt
```

| 评测 | 每档 40 回合 | 对照作者结果 |
|---|---|---|
| 控制器读取带噪声的模拟球状态 | 额外延迟 0、1、2、3、4 帧，共 200 回合 | 97.5% |
| 从模拟腕部相机检测橙球、估计位置和速度，再驱动同一控制器 | 额外延迟 0、2、4 帧，共 120 回合 | 113/120，约 94.2% |

仿真成功按环境判定，回合持续到 10 秒且结束时球距拍面中心小于 6 cm。记录各档成功数、平均回合长度和末端距离，以及相机评测的估计误差。如果只有相机组下降，先查看检测与估计误差。如果两组均下降，先核对版本、权重和随机化设置。

## 3. 可选：复现训练

- [ ] 按发布配置重训 PPO。默认 6 个进程，每个 4 个环境，每次更新采样 128 步，共 9500 次更新，约 2918 万步。作者报告约 2 小时，实际用时以本机训练日志为准。
- [ ] 固定发布控制器采集 50 万帧并训练估计器。作者发布估计器时使用过较早的控制器，因此这里比较闭环指标。

```bash
python -m sim.train_controller --name repro_ppo --iters 9500 --act-hist 3 --grip-rot -90 --max-latency 4 --home-penalty 0.1 --servo-rand --ball-noise 1.0
python -m perception.estimator --name repro_est --controller weights/controller.pt --frames 500000
```

- [ ] 用第 2 阶段的参数复测。先只把控制器换为 `--controller outputs/controller/repro_ppo/best.pt`，再单独把估计器换为 `--eval outputs/estimator/repro_est.pt`，最后在相机评测中同时替换两者。使用独立日志名。训练中断可用 `python -m sim.train_controller --name repro_ppo --resume` 从 last.pt 续训。

## 4. 真机操作命令

- [ ] 准备已组装、可连接的 SO-101 follower、对应供电和数据线、腕部摄像头、已建模扇托盘及橙色乒乓球。固定底座，调整夹持角度，使腕部相机从侧面看到拍面边缘。用发布权重做首轮测试。
- [ ] 在第 1 阶段的环境里安装硬件依赖。确认真实串口和摄像头，替换下面的示例值。已有校准时使用相同 ID 并跳过校准命令。

```bash
uv export --frozen --extra hardware --no-emit-project --format requirements-txt -o outputs/repro/hardware-requirements.txt >/dev/null
uv pip sync --require-hashes outputs/repro/hardware-requirements.txt
arm_port=/dev/ttyACM0
wrist_cam=/dev/video0
arm_id=my_follower
lerobot-calibrate --robot.type=so101_follower --robot.port="$arm_port" --robot.id="$arm_id"
```

- [ ] 先夹拍，再托住机械臂运行姿态向导。调整至拍面水平，按 Ctrl+C 将本机姿态存到 hardware/home.json。夹拍使用脚本的负载控制。
- [ ] 使用 dry 模式，将球依次放在中心和不同位置，确认终端显示 seen、中心估计接近零、移动后估计随之变化。取走球，清空运动空间，再测关节及画面延迟。训练覆盖 0–4 个额外控制周期（每周期约 33 ms），测得的指令到画面响应还包含舵机动态，应结合脚本输出解释。

```bash
python -m hardware.run_real --port "$arm_port" --id "$arm_id" --grip-only
python -m hardware.pose_guide --port "$arm_port" --id "$arm_id"
python -m hardware.run_real --port "$arm_port" --cam "$wrist_cam" --id "$arm_id" --dry --seconds 30
python -m hardware.measure_latency "$arm_port" "$wrist_cam" --id "$arm_id"
```

- [ ] 启动闭环，待 ARMED 后从拍面中心放球，手退出运动范围。建议按同一放球方式做 10 次，逐次记录从 CONTROL ON 到掉球或 HOLD 的时间、是否达到 10 秒和停止原因。保存 logs/ 下的数据和录像。10 次是本地测量建议，作者仅报告真机能平衡。
- [ ] Ctrl+C 结束控制后，舵机仍然带力。先托稳机械臂和球拍，再执行卸力。

```bash
python -m hardware.run_real --port "$arm_port" --cam "$wrist_cam" --id "$arm_id" --record 60
# 退出控制并托稳机械臂后执行
python -m hardware.torque_off --port "$arm_port" --id "$arm_id"
```
