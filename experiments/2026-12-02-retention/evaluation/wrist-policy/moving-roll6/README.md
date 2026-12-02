# 滚转回程时的腕视接手

本轮复用 11 月 28 日同一装夹的两次滚转录像，在 SO-101 的腕部还在回程时接手。EARLY 的球最终越过扇尖，STEP 的回程晚约 0.30 秒，球在右瓣停住。下表每格为 CPU MuJoCo / GPU MJWarp 各自留满 300 秒的次数。同一格内使用相同的相机、初速、电机、自旋和曲面。每行只源于一次真实释放的多种仿真扰动。[录像关键帧](moving-side.jpg) · [两路球心与扇面姿态](moving-side.json)

| 复核 | 每个后端的起点数 | 维持接手时目标寄存器 | 原六拍双腕 | 新双腕 |
|---|---:|---:|---:|---:|
| 仅用 EARLY 训练，在 EARLY 复核 | 24 | 11 / 0 | 14 / 12 | 17 / 12 |
| 同策略移至 STEP | 24 | 0 / 0 | 9 / 7 | 0 / 0 |
| 两段共训首帧位置条件，EARLY 新扰动 | 24 | — | 18 / 12 | 21 / 12 |
| 同一首帧条件，STEP 新扰动 | 24 | — | 11 / 8 | 11 / 8 |

前两行还复演了上一轮首拍制动，留满次数与原六拍相同。后两行重新抽取初始状态，仍使用第一批复核中的三个预留曲面。首帧条件的训练已使用两段录像。两次抽样之间的计数不作逐例比较。首帧条件在原联合困难带速格留满 60 秒 **49/72**，原六拍也是 **49/72**；在更换种子的困难释放上分别为 **49/72、48/72**。原三种子正式评估门槛仍为每种子每个困难格至少 58/72，本轮只运行开发集。[单段训练](training.json) · [单段长时复核](long.jsonl.gz) · [首帧条件及参数](gated-selection.json) · [首帧条件长时复核](gated-long.jsonl.gz) · [困难格复核](gated-dev6.jsonl.gz)

## 同一策略处理手推与腕部回程

合并两个已训练的制动分支，用首拍编码器和目标寄存器选择。滚转实读与起始读数相差至多 1 计数、目标与实读相差至多 5 计数时，使用上轮的首拍手推制动。其余情况使用本轮带 12 毫米首帧位置条件的回程策略。朝向、触发、实际目标与退出仍由腕视和寄存器观测决定。已用标准仿真评估入口加载冻结配置。[可加载策略](joint-policy.json)

在另两个通过原九段实录的曲面上，用新种子扰动相机、潜在初速、自旋和延迟。每种起点各 16 次，同一行每个策略遇到完全相同的起点。记录类型在确定分支时不可见。

| 起点 | 原六拍 | 仅上轮首拍制动 | 仅回程制动 | 合并策略 |
|---|---:|---:|---:|---:|
| 静腕、手推向右 | 6 / 3 | 11 / 14 | 6 / 3 | **11 / 14** |
| EARLY，腕已停稳 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| EARLY，腕在回程 | 11 / 8 | 11 / 8 | 14 / 7 | **14 / 7** |
| STEP，腕在回程 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| 合计，分母各 64 | 23 / 17 | 28 / 28 | 26 / 16 | **31 / 27** |

合并策略的 300 秒封顶均值为 CPU 147.1 秒、GPU 128.3 秒，原六拍为 109.8、81.7 秒。手推是双后端均获益的起点。较早回程的收益只在 CPU 上重现，在这组 GPU 扰动中少留满一次。较晚回程和腕停后的右滚仍待改善。合并策略在全 720 个原 dev6 释放中留满 60 秒 664 次，原联合困难带速格为 49/72，新种子困难格为 48/72，两组均与原六拍相同。[新扰动与物理初值](joint-inputs.json) · [逐条留存](joint-long.jsonl.gz) · [完整汇总](summary.json)

## 接手时可用的观测

侧视用同一固定相机、实物外缘和印字，逐帧恢复移动扇面。空间上留出约四分之一的印字点，EARLY 和 STEP 的留出点逐帧均方根重投影误差中位数分别为 0.77、0.50 像素。在动作后 0.3–1.3 秒，两路相机的球心均方根差为 3.90、3.05 毫米。侧视用于复原物理初态和检查预测。控制器只收到届时可用的腕视与寄存器前缀。[逐帧记录](moving-side.json) · [带时间戳的起点](moving-anchors.json)

- EARLY 在动作后 0.600 秒首次满足接手条件。滚转实读 2079、目标 2090，最近三拍估计速度约 75 计数/秒。按已到达的三帧腕视外推，球在扇心右侧 6.1 毫米、向尖端 8.4 毫米处。
- STEP 在 0.900 秒首次满足条件，滚转实读 2078、目标 2090，速度约 60 计数/秒。此时球已在右侧 20.2 毫米、向尖端 8.9 毫米处。
- 两段均沿用编码器与腕视 40 毫米边界。之前越过编码器窗口的部分只作为已记录历史。接手是新启动的仿真反事实。俯仰实读为 2354，历史俯仰目标分别为 2356、2355，接手时均限至 2354。将扇面平动和转动叠加到相对球速后才开始积分。
- 用两段空载实录拟合同向运动死区，再用这两段带球录像复核。从目标历史重建驱动仍要到达的位置，接手后 0.30 秒的编码器预测均方根误差分别为 1.30、1.35 计数，直接以当前编码器重设驱动为 3.16、3.51 计数。首个接手点之前的球面印字不足以恢复三轴自旋。加入夹爪遮挡与固定像素对照后，这两条回程记录均未得到可用于接触拟合的角速度。[电机拟合](moving-motor.json) · [自旋拟合及留出帧](moving-spin.json)

单段训练每个种子搜索 56 套普通双腕目标，按两个曲面和两个后端的最差平均留存选模。冻结的主种子在 EARLY 获益，移至 STEP 则在两端全部提前掉球。随后用两个训练曲面、两个释放、四个可见位置阈值重选分支。选出的分支仅在首帧可见横向距离不超过 12 毫米时待命，随后须看到向外球速至少 15 毫米/秒、横向距离至少 12 毫米、滚转目标向外领先实读至少 3 计数才动作。编码器、坐标和速度取自当时观测。原六拍在其余情况下继续控制。单段训练三个种子的原困难格成绩为 48、49、48 次，主种子在全 720 个原开发释放中留满 662 次。[训练与随机配置](training.json) · [两段联合训练](gated-train.jsonl.gz) · [通用开发复核](summary.json)

## 哪些扇面能解释实录

实测 STEP 在动作后约 3 秒起停在右瓣，随后 33 帧的平均球位为右侧 81.90 毫米、向尖端 18.45 毫米，二维均方根波动 0.45 毫米。最后一帧在 6.09 秒仍见球在扇面上。从此处用局部二次拟合的初速重新开始，三个留出模型的静止段轨迹误差约 0.8 毫米；单独一次初速或曲面造成的大漂移不能代表整组模型。[短段初值与时序](lobe-shots.json)

在右瓣试了 64 个浅凹，保留原平面和仅增加相同三角面的平面对照。拟合只用 STEP 的 1.8、2.1、3.0 秒附近三段和两个训练模型。三个预留模型、两档自旋上，STEP 另两个起点的短段球心误差从原几何的 CPU/GPU 5.41/5.39 毫米降至 2.99/2.99 毫米。仅细分平面为 5.08/5.05 毫米。EARLY 独立短段则从 4.44/4.43 增至 5.22/5.22 毫米。施加实测编码器回程、从扇心附近复演时，两种外圈几何的前 0.7 秒误差相同。浅凹保留为局部形状假设。[几何搜索](lobe-fit.json) · [三种几何短段复核](lobe-check.jsonl.gz) · [两段全轨迹及自旋对照](lobe-transfer.jsonl.gz)

原有 11 个九段实录时间合格的模型，从 STEP 首个可接手时刻按历史编码器回放，两档自旋、腕视三帧或侧视初速均提前掉球。即使用随后 0.27 秒的侧视片段帮助离线估计接手球速，三种留出模型在前 0.7 秒的 STEP 平均二维误差仍有 CPU 13.3、GPU 11.8 毫米。重拟合中央坡度和局部高度后，最优候选把原对照曲面 STEP 的这项误差从 12.9/11.2 毫米降到 9.4/7.7 毫米，却漏掉了三项既有时间检查。按 EARLY 的中心初速回放，它还将真实掉球预测成了留在扇面上。图中实线、虚线分别是 CPU、GPU，轨迹截至离面或最后实测帧。[轨迹图](return-paths.png) · [11 个原曲面](historical-paths.jsonl.gz) · [中央曲面重拟合](core-fit.json) · [两段回放分项](core-history.jsonl.gz)

对 11 个合格旧模型和 3 个新模型做了 165 次插值，完整复核 33 个候选，3 个仍通过原九段实录时间检查。三个都是 6% 新系数、94% 原系数。按首个接手点的侧视初速与纯滚动回放，它们在 STEP 的剩余留存为 CPU 2.90–2.95 秒、GPU 2.50–2.54 秒，而录像在接手后约 5.15 秒仍有支撑。[插值及逐项判据](blended-core.json) · [时间及二维轨迹](blended-history.jsonl.gz)

### STEP 球面印字勘误

在 0.90–1.30 秒的六次相邻帧转换中，原跟踪的 50 对特征有 49 对碰到夹爪遮挡区。把这些点假定为图像中静止，留帧误差为 0.28 像素，原球面旋转模型为 1.30 像素。遮挡后只剩 1 对。撤回此前报告的 −3.82、−3.59 弧度/秒及由其推断的局部低滑动或低扭转摩擦。原有摩擦参数和对应的控制留存保留为假设条件下的历史仿真。合并策略的选参独立于该项自旋测量。[逐帧图与重算](../rest-roll6/README.md) · [历史接触敏感性](spin-contact.json) · [历史控制对照](local-control.jsonl.gz)

## 复算

从仓库根目录运行。侧视和印字提取使用本机归档的两段原始录像、系统 Python 的 OpenCV 与 SciPy。物理及控制复核使用项目虚拟环境和 CUDA MJWarp。所有轨迹和留存秒数均来自本地归档或仿真。

~~~sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
s=experiments/2026-12-02-retention
prior=$s/evaluation/wrist-policy/outline-control6
out=/tmp/so101-moving-reproduction
/usr/bin/python3 "$s/moving_side_observation.py" --out "$out" --prior "$prior"
.venv/bin/python "$s/fit_moving_motor.py" --out "$out"
.venv/bin/python "$s/moving_anchors.py" --out "$out"
/usr/bin/python3 "$s/moving_spin.py" --out "$out"
for task in train check development; do
    .venv/bin/python "$s/train_moving_return.py" --out "$out" --task "$task"
done
.venv/bin/python "$s/check_moving_paths.py" --out "$out"
.venv/bin/python "$s/train_return_gate.py" --out "$out"
.venv/bin/python "$s/fit_parked_lobe.py" --out "$out"
.venv/bin/python "$s/check_return_spin.py" --out "$out"
.venv/bin/python "$s/check_spin_transfer.py" --out "$out"
.venv/bin/python "$s/check_return_transfer.py" --out "$out"
.venv/bin/python "$s/fit_return_core.py" --out "$out"
.venv/bin/python "$s/check_core_control.py" --out "$out"
.venv/bin/python "$s/blend_return_core.py" --out "$out"
.venv/bin/python "$s/check_blended_control.py" --out "$out"
.venv/bin/python "$s/train_return_contact.py" --out "$out"
.venv/bin/python "$s/check_joint_return.py" --out "$out"
.venv/bin/python "$s/check_local_contact_control.py" --out "$out"
/usr/bin/python3 "$s/report_moving_return.py" --out "$out"
~~~
