# 留球环境开训校核 · 2026-12-02

使用已有记录离线复演。关节运行在编码器模型中，球在 MuJoCo 3.17.0 中接触实测四瓣扇面。下表是环境开发结果。PPO 策略成绩须在冻结场景上另行测量。

## 接触

以 480 Hz 积分自由球和固定扇面的接触，世界重力固定，依据同一四点测高和各场实测姿态旋转扇面。原生模型与候选使用相同起点。静止片段从录像的稳定可见窗口开始。两次轻推从手离开后第三个可见腕视位置开始，以前三点估速；侧视离面区间也换算到第三帧的时间原点。每组带速参数等权比较无初始自旋和初始纯滚动。首次达到 40 mm 后继续积分，以球离开上表面且跌到扇面以下确认，回记最后支撑时刻。

| 记录 | 实测区间或下限 | 原生模型 | 速度相关滚阻候选集合 |
| --- | --- | --- | --- |
| 中心静放 A | ≥8.68 s | 1.35 s | 9/9 保持到观察结束 |
| 中心静放 B | ≥21.55 s | 1.33 s | 9/9 保持到观察结束 |
| 向右轻推，第三帧起 | 2.48–2.88 s | 中位 1.14 s | 中位 2.04 s，四分位间距 0.52 s |
| 斜向轻推，第三帧起 | 0.54–0.84 s | 中位 0.72 s | 中位 0.84 s，四分位间距 0.12 s |
| 11 月 28 日另一次推后停稳 | ≥12.75 s | 1.06 s | 6/9 保持到观察结束 |

候选采用六维接触。球和扇面同时设置切向摩擦系数 0.04、0.08、0.16；运动滚阻长度为 0.30、0.35、0.40 mm，低速极限取 0.80 mm，过渡速度取 2 mm/s。后三者通过球相对于静止扇面的切向速度连续过渡。用于运动扇面时须改为相对表面速度。以上均为建模假设。恒定滚阻对照的 8 组组合仅 2 组同时满足两个中心静放的观察下限。[逐条结果](contact-replays.json)

两段轻推均属公开开发记录。向右轻推中位时间比实测区间下界早 0.44 秒，接近拟定的 0.50 秒容差。两段中心静放都留满，并不保证位置绝对静止。11 月 28 日的第三段只检验推后已经停稳能维持多久，使用实测停稳中位位置和零初速，无法用于推前轨迹预测。此段在本轮试验参数范围提出后才加入，3 组参数仍失球。跨次装夹坡度和局部形状尚未区分。

## 腕部

滚转采用仓库已有的方向相关起动阈值、回差与一阶响应模型。对六组整场空扇面记录等权拟合，目标含全轨迹均方误差、两个极值和终点误差。新滚转拟合的正、负起动阈值为 10、10 个计数，正、负向剩余偏差为 5、7 个计数，每个 30 Hz 周期响应比例 0.35。俯仰沿用早期空载拟合。

核对使用另外四组存档，含空扇面、实腕驱动模拟球和有球动作。按各段首次动一个计数、第一次反向动一个计数打分，同时要求时差不超过 0.10 秒、两极值与末段误差均不超过 2 个计数。每个方向的计数为通过事件数 / 观察事件数。

| 使用的腕部参数 | 滚转负向 | 滚转正向 | 俯仰负向 | 俯仰正向 |
| --- | --- | --- | --- | --- |
| 旧模型 | 10/13 | 10/15 | 4/5 | 5/6 |
| 新模型 | 11/13 | 12/15 | 4/5 | 5/6 |

首次反向之后的多次换向未作为独立事件计数。短行程的错误预测和试次终点误差保存在逐段明细中，同一场内的重复动作有相关性。新模型的选型受旧模型在这批记录上的表现启发，因此这些记录用于开发校核；正式策略验收单独冻结场景。[腕部参数及逐事件核对](wrist-refit.json)

## 复算

从仓库根目录运行。三个入口仅使用本地文件。

```sh
PYTHONPATH=. .venv/bin/python experiments/2026-12-02-retention/qualify_contact.py
PYTHONPATH=. .venv/bin/python experiments/2026-12-02-retention/qualify_wrists.py
PYTHONPATH=. .venv/bin/python experiments/2026-12-02-retention/fit_roll.py
```

## 运动扇面上的 PPO

球和四瓣扇面在同一个 MuJoCo 模型中积分。五轴实测就位误差共同决定坡度，两个腕关节沿拟合的编码器响应运动。滚阻用球心相对于所在扇面点的切向速度计算。固定持位在这套环境里重放了上表五段记录。[逐次复演](moving-contact.json) · [训练与验收方案](../../docs/superpowers/specs/2026-12-02-mujoco-retention-design.md)

策略每秒决策 30 次，输入有延迟的球位、估计球速、帧龄、腕部状态及 18 拍动作历史，每轴每拍增量上限为 2 个寄存器计数。40 mm 观测停止线触发后保持关节目标，继续记录球是否留在扇面。相机时间间隔、到帧延迟及噪声取自两段静球录像，重大曝光切换下的绝对位置偏差仍缺独立验证。固定持位、速度规则和学习策略共用执行层、同一释放和同一传感器时序。

| 验收场景参数 | 首轮固定设置 |
| --- | --- |
| 位置与速度 | 中心半径 0–5 mm，偏心半径 5.01–24 mm，各半。静放初速为零；带速取两个已有轻推估计的模长范围 34.54–62.11 mm/s，以 48.32 mm/s 分段、八向均衡。除实录方向外均为合成。初始自旋覆盖无旋至纯滚动 |
| 接触 | 常规切向系数 0.08 / 0.12 / 0.16，运动滚阻长度 0.30 / 0.35 / 0.40 mm。低摩擦组为 0.04 / 0.05 / 0.06 与 0.30 / 0.325 / 0.35 mm 的九种组合。低速滚阻极限 0.80 mm，过渡速度 2 mm/s。参数代表可行模型，切向系数未经直接测量 |
| 重复定位 | 留出三段整组五轴角度，保留轴间相关性。起动阈值每轴每向扰动至多 1 个计数，响应速率乘 0.83–1.15，再乘 0.86–1.04。额外整体坡度误差每轴 ±0.35°，均为对实测残差的建模范围 |
| 曲面 | 三次实测高度分别构造向尖、向右、向左偏低的剖面。正式曲面组每格三类剖面与仅合成曲面的场景各占 1/4；其中向左偏低的原始剖面留出。实测剖面缩放 0.55–1.0，叠加系数幅值 0.25–0.75 mm 的平滑曲面。测点之间的曲率为假设 |
| 压力测试 | 局部滑区半径 8–16 mm，中心滑动摩擦与运动滚阻分别降至背景的 30%、55%。半数场景在第 20 秒施加模长 35 mm/s 的额外滚动速度，余下场景的电机速率因子取 0.65，实测曲面的缩放取 1.25。逐次记录是否进入滑区、扰动前已落/运动/停稳 |

两种配方在同一 80 个开发场景上选模。v2 从随机权重训练。v3 加入左右镜像曲面，用历史速度规则初始化动作网络，然后用相同的留球秒数奖励更新全部权重。两者课程均按 10、30、60 秒增加观察上限。每个种子 1,536,000 个控制步，每 25 次更新评估一次，三个种子均使用相同预算。全程为仿真计算。

从仓库根目录运行，seed 依次取 1、2、3。v3 在相同训练命令上增加 `--brake-prior --lr 0.00008 --ent-coef 0.001`，并使用 v3 的对应实验名。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -m sim.train_controller --retention --measured-domain \
  --seed 1 --workers 6 --envs-per-worker 4 --iters 500 --steps 128 \
  --gamma 0.9995 --lam 0.99 --reward-scale 1 --save-every 25 --name dec02-retention-v2-s1
.venv/bin/python -m sim.eval_retention --split dev --measured-domain --per-cell 8 \
  --horizon 60 --workers 6 --out outputs/retention-training/dev-measured-baselines.jsonl
```

正式测试固定清单的生成器使用种子 910700，压力测试为 713900，各场景种子由组别与组内索引派生。主试验共 2,000 个独立场景，逐条记录在同一条件下的 300 秒主策略和基线结果，以及另两个种子的 60 秒结果。策略权重和场景在开启正式测试前冻结。逐回合清单支持从中断点继续。

正式集开启前固定首轮主策略为 v3 种子 1 第 450 次更新，开发集 60 秒封顶平均时长 48.32 秒。独立训练的另两份权重为第 175 和 25 次更新。固定持位与速度规则在同一开发集为 44.24 和 46.46 秒。[选模明细及权重哈希](policy/selection.json) · [压力测试及后续训练](feedback-protocol.md)

在相同的水平扇面上，初速 60 mm/s、无初始自旋，运动滚阻长度取 0.30 mm。一个相机周期后，切向系数 0.04 和 0.16 的接触点相对滑速分别为 28.33 和 0.17 mm/s。另从纯滚动开始，固定切向系数 0.16，运动滚阻长度从 0.30 增至 0.40 mm，在一秒内的位移由 20.4 减至 15.3 mm。[逐拍球速与接触点滑速](evaluation/contact-slip.json)

首轮 240 个压力场景均完成三策略配对。120 个预定第 20 秒轻推的场景中，冻结 PPO 有 74 个在推前落球，46 个在推前停稳，16 个最终留满 60 秒；固定持位和速度规则最终分别留满 56 和 59 个。其余 120 个含空间滑区和慢腕响应的场景，三者分别留满 68、87、89 个。进入滑区的次数字段按实际轨迹统计。该项显示首轮 PPO 对这些扰动的适应不足。[压力测试分项统计](evaluation/stress.json)

### 首轮正式复算

完整的实测来源、数据复用、单位、版本和文件哈希见[数据索引](data-index.json)。以冻结提交 `89ea444` 的物理和场景生成器开展主评测。当前评测器还支持后续配方，原始清单及权重哈希可用于确认首轮复算相同。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
run_dir=outputs/retention-training
study=experiments/2026-12-02-retention
.venv/bin/python -m sim.eval_retention --split test --per-cell 200 --horizon 300 \
  --measured-domain --workers 22 --policy ppo-s1="$study/policy/seed1.pt" --out "$run_dir/formal300.jsonl"
.venv/bin/python -m sim.eval_retention --split test --per-cell 200 --horizon 60 \
  --measured-domain --workers 6 --skip-baselines --policy ppo-s2="$study/policy/seed2.pt" \
  --policy ppo-s3="$study/policy/seed3.pt" --out "$run_dir/formal60.jsonl"
.venv/bin/python -m sim.eval_retention --split stress --per-cell 24 --horizon 60 \
  --measured-domain --workers 3 --policy ppo-s1="$study/policy/seed1.pt" --out "$run_dir/stress60.jsonl"
.venv/bin/python "$study/historical_releases.py" > "$run_dir/historical.json"
.venv/bin/python "$study/collect_evidence.py" "$run_dir" "$study/evaluation"
/usr/bin/python3 "$study/survival_figure.py" "$study/evaluation/formal300.jsonl.gz" "$study/evaluation/survival.png"
.venv/bin/python "$study/report_acceptance.py" "$study/evaluation"
```

绘图使用带 Matplotlib 的系统 Python。仿真、选模和统计均使用项目虚拟环境。

限幅复核在 160 个不同释放上持续给两个腕轴饱和的正反向命令，其中 32 个场景插入视觉中断。12,643 个控制周期内两轴每拍最大改变量都是 2 个计数，触及了规定的四个寄存器端点。3,552 个已锁存周期里目标变化为零，MuJoCo 警告计数为零。该复核独立于正式成绩。[约束复核结果](evaluation/limits.json)

### MJWarp 并行训练与 CPU MuJoCo 复验

在 RTX 5060 Ti 上完成 12 代、3 个独立种子的鲁棒策略训练，共 14,112 次带球仿真，用时 20 分 23 秒。每批最多包含 8 个同类碰撞几何的释放，每个释放并行比较 14 份策略。GPU 以 480 Hz 计算完整机械臂与扇面接触、速度相关滚阻、局部滑区和脱离支撑。CPU 以 30 Hz 运行实测舵机响应、相机延迟、停令和策略更新。腕位、摩擦和高度场在各释放间独立。

训练期间每秒读取一次整卡利用率，1,221 次采样的中位数为 50%。同配置首代单独计时，GPU 用时 36.16 秒，18 进程 CPU 用时 12.75 秒。最终代码又跑了一遍首代，通过默认后端自动选择了 CUDA，用时 38.94 秒，此时 CPU 同时在复验策略。以上时间包含进程启动，GPU 使用已有的内核编译缓存。

原 CPU MuJoCo 在同一批 540 个开发场景上复验了 9 份 GPU 训练权重。按原规则选出的种子 2、第 8 代策略，60 秒封顶的平均留球时间为 54.26 秒。同批普通反馈规则为 48.59 秒，历史 CPU 训练的 v5 为 54.97 秒。主策略在低摩擦运动释放中有 49/54 次留满 60 秒；低摩擦、定位误差与扇面变形叠加后，静止和运动释放分别为 41/54 和 39/54，均低于 44/54 的开发门槛。300 秒独立验收集继续封存。[选择规则与分组成绩](mjwarp-robust-policy/selection.json)

固定策略和释放种子做了六组逐拍对照。两个后端对四次留满 6 秒、两次掉球的判断一致，三个触发 40 mm 停令的时刻也相同。一次复合扰动掉球的时刻相差 0.042 秒；在实测翘曲扇面上，同一时刻的球心位置最多相差 12.63 mm。GPU 采用单精度求解，每个物理步更新滚阻；CPU 参考实现随接触状态每 1–4 步更新滚阻。正式成绩继续使用原 CPU 评测器。[逐释放对照](evaluation/mjwarp-parity.json)

112 个世界的训练吞吐以及 CPU、MJWarp 两套评测器上的配对等效检验，见[性能与训练质量对照](evaluation/mjwarp112/README.md)。

在装有 CUDA 的主机上可用以下命令复算训练。选择 `--backend mjwarp` 会要求使用 GPU，`--backend cpu` 使用历史参考实现。默认 `auto` 在已安装 MJWarp 且 CUDA 可用时选择 GPU。

```sh
uv pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ 'mujoco-warp==3.17.0' 'warp-lang==1.20.0'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -m sim.train_retention_pulse --backend mjwarp --robust \
  --out outputs/retention-training/mjwarp-reproduction
SO101_TEST_CUDA=1 .venv/bin/python -m unittest discover -s tests -p test_retention_mjwarp.py
```

### 右低实录、曲面误差与松手后双腕控制

在最新一轮 2,000 个独立释放中，同一普通双腕反馈策略在空扇抬尖后的 300 秒封顶平均留存为 265.65 秒，原姿态为 218.10 秒。使用相同抬尖起手的速度规则达到 269.76 秒。三个训练种子均无低位锁存，联合困难工况未通过。试验均在仿真中完成。[独立验收、冻结权重与逐次结果](evaluation/wrist-policy/preposition-test5/README.md)

两段同装夹右低真球录像显示，保持测得的整体坡度，在尺子半个分度内改变中央三点的局部高度，对随后 0.15 秒的向右位移有明显影响。研究记录保存了实测球心、滚阻和自旋对照、540 个原开发释放上的策略比较，以及相同五轴指令下的重复就位复演。[训练结果与复算入口](evaluation/wrist-policy/README.md)
