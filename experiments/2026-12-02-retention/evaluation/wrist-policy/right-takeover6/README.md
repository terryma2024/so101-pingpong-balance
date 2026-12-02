# SO-101 向右来球的接手与留存

在相同的右推实录起点、四个预留曲面和每个曲面 12 组扰动上，原六拍双腕策略在 CPU MuJoCo 和 GPU MJWarp 分别留满 300 秒 39/48 和 23/48 次。新策略在接手后第 7 拍按腕视球速决定是否加一段双腕制动，成绩为 40/48 和 32/48。每一对控制器共用接手时刻、观测、初始自旋假设、电机模型和延迟。这 48 次是从同一次实录构造的仿真扰动。全程只使用存档录像、编码器和仿真。[逐次复演](decision-long.jsonl.gz) · [配对统计](summary.json)

## 接手时究竟观测到了什么

右推录像的侧视第 551 帧还能看到可能的手指接触，第 553 帧手已离开。若两路相机有相同延迟，腕视 904–906 帧是松手后的前三帧。末帧的球心向右偏 24.0 毫米，横向速度为向右 33.1 毫米/秒，向扇尖的分量为 9.9 毫米/秒。按侧视接收时刻保守判定脱手，再扣除腕视 40 毫秒成像延迟，则使用 905–907 帧。外推到控制器接手时球心向右偏 28.0 毫米，速度分量分别为 31.6 和 7.7 毫米/秒。两种时钟假设和球面轮廓估速均进入扰动清单；控制器仅能读取已收到的画面。[脱手帧](right-release.jpg) · [初值和曝光时间](release.json)

侧相机的球心像素到扇面坐标只用原右推录像拟合。分块交叉验证选出零相对延迟的透视映射，误差为 0.81 毫米。原录像有 25 个可用侧视轮廓，其中 21 个有可配对的腕视坐标。固定映射转到两段同装夹录像，滚转腕停稳后的右滚与低角度释放分别有 21 和 12 个配对点，两路相机的平面球心均方根差为 2.01 和 1.60 毫米。在腕视短暂丢球的区间，侧视仍能看到球滚到最右和离开扇面。从选定的腕视接手时刻算起，两段实录的剩余留存区间分别为 3.59–3.89 秒和 1.22–1.47 秒。[逐帧坐标](side-paths.json) · [三段侧视录像的离面前后](side-falls.jpg)

两路球心都沿用了腕视的毫米标定。另用直径 40 毫米的实体球复核尺度。对转移距离至少 30 毫米的帧对，从侧视轮廓半径和像素位置反推球心。令侧相机焦距取 400、520、650、800 像素，轮廓半径整体偏移 −1、0、+1 像素。仅取相机横纵平面上的位移分量，其与转移距离的比值中位数在右推为 1.06–1.15，在腕停后的右滚为 1.15–1.24，在低角度释放为 0.84–0.94。深度分量对焦距更敏感。侧相机内参未经独立实测，各帧对也共享观测，这项检查提示了尺度疑点，尚不足以确定扇面坐标的修正倍率。以下结果均使用原坐标。[球径敏感性及全体帧号](side-distance.json)

## 用实录约束模拟

1. 在原右推和较早的俯仰腕动掉球轨迹上构造 15 个短段，按各段起点重新初始化物理状态，拟合坡度、滚动阻力和九个局部高度参数。局部端点的逐坐标均方根误差从 3.72 降至 1.76 毫米。随后将整段轨迹和掉球时间加入搜索，在 800 个候选及原模型里选取 41 个作双后端复核，31 个通过原七段实录的时间检验。[短段拟合](physical-fit.json) · [整段复核](fit.json)
2. 将这 31 个模型及此前最接近俯仰腕动轨迹的模型转到两段额外录像。在 CPU 和 GPU 上同时满足两段时间检验的模型为 0/32。将腕停后的右滚纳入拟合，又搜索 960 个候选，对 48 个复核。低角度释放没有进入这轮搜索损失；前一轮已看过其表现，所以它只能作为迁移检查。最终只有 5-155 同时通过六段掉球和三段静放的时间判据。掉球判据要求各自旋初值均掉球，同一后端的平均掉球时间在实录区间向两侧各放宽 0.5 秒的范围内。三段静放的最大漂移为 CPU 0.06–0.19 毫米、GPU 0.14–0.37 毫米，对应真实记录为 0.30–0.87 毫米。[迁移结果](independent-physics.json) · [九段复核](three-fit.json) · [静放漂移](stationary-drift.json)
3. 即便通过全部时间检查，5-155 对纯滚动右推预测的最右点也只有 35.2 和 34.8 毫米，录像映射值为 49.9 毫米。腕停后的右滚对应 40.7 和 42.3 毫米，录像约 55 毫米。曲面、接触和相机尺度仍存在不确定性。[实录与模拟轨迹图](nine-record-paths.png)
4. 用同装夹的两段空扇滚转记录重新拟合死区和响应速率，另取两段带球编码器检验。原滚转模型的误差为 2.94、2.35 个计数，新模型为 1.29、1.30 个计数。局部逐轴对照用新参数；四曲面长时复核交替使用两组电机参数。[编码器和预测轨迹](roll-servo.json)

## 两轮训练和逐轴对照

第一轮在两个曲面上训练三组腕视制动策略。按训练成绩选出的候选在另三个曲面的 36 组右推扰动上，两端各留满 24 次；固定腕为 0/36，原六拍为 CPU 31/36、GPU 30/36。三个种子的通用困难带速成绩为 49、48、48 次，分母均为 72。[第一轮控制器](stroke.json) · [36 次复演](right-long.jsonl.gz) · [开发门槛](gate.jsonl.gz)

第二轮允许控制器维持原反馈。取三个训练曲面、每个十组初值，将六种双腕制动及四种决策时机配对复演。另用 60 个困难开发释放筛选。训练选定在第 7 拍检查腕视估计的向扇尖速度是否超过 12.05 毫米/秒，通过后仍须满足横向位置和速度条件才制动。制动持续 16 拍，向右来球时给出相对起点 −14 计数的滚转目标和 2314 的普通俯仰目标；每拍目标步长仍受限。按实际控制代码复演训练样本，14 秒留满数从 37/60 增到 43/60。下表每格为同一条件下的 CPU / GPU 留满次数，分母均为 12，封顶 300 秒。[决策参数](decision.json) · [训练选择和复演核验](decision-selection.json)

| 预留曲面 | 原六拍 | 第一轮双腕制动 | 腕视条件制动 |
|---|---:|---:|---:|
| 4-86 | 12 / 8 | 12 / 12 | 12 / 11 |
| 3-9 | 8 / 2 | 4 / 3 | 6 / 3 |
| 4-68 | 11 / 5 | 12 / 12 | 12 / 9 |
| 5-155 | 8 / 8 | 12 / 12 | 10 / 9 |

另在 5-155 上固定使用新滚转电机参数，同一扰动对照逐轴屏蔽。腕停后的右滚实录持位目标为 2356，超出常规俯仰上限。该组主动接手只在接手时把目标改为 2354，保留真实编码器 2354 和此前的观测历史；低角度释放只用于被动物理复核。三种评测入口的原六拍在 24 次配对上的留满结果与脉冲时刻完全一致，CPU 时间一致，GPU 不同批次宽度的掉球时间最大相差 0.011 秒。[输入清单](nine-motor-inputs.json) · [原策略逐轴](nine-original-axes.jsonl.gz) · [第一轮逐轴](nine-axes.jsonl.gz) · [腕视条件制动迁移](decision-transfer.jsonl.gz)

| 实录起点，每组 12 次 | 固定腕 | 原六拍仅滚转 | 原六拍仅俯仰 | 原六拍双轴 | 第一轮双轴 | 腕视条件制动 |
|---|---:|---:|---:|---:|---:|---:|
| 手推向右 | 0 / 0 | 0 / 0 | 12 / 12 | 4 / 1 | 12 / 12 | 8 / 4 |
| 滚转腕停稳后 | 4 / 0 | 0 / 0 | 10 / 9 | 3 / 0 | 9 / 9 | 3 / 0 |

在另一个更贴近原右推轨迹的模型 3-108 上，同样的 12 次手推，第一轮双轴为 0 / 0，原六拍为 6 / 11；腕停后的右滚，第一轮为 1 / 0，原六拍为 9 / 3。改变接触模型足以改变控制器的排序。[同一输入在另一曲面上的逐轴对照](local-axes.jsonl.gz)

## 通用开发集

在 dev6 的 720 个释放上，腕视条件制动留满 60 秒 665 次，封顶平均 55.65 秒，原六拍为 666 次。两个策略在原困难带速组均为 49/72，在另抽的困难带速组均为 50/72。开发门槛为 58/72，因此保留原策略作为通用对照，正式测试集继续封存。下一项值得核实的是用独立扇面尺度复核两路相机的毫米坐标，尤其是右推折返点附近。[完整汇总](summary.json) · [原困难带速组](decision-gate-dev6.jsonl.gz) · [新增困难带速组](decision-gate-fresh.jsonl.gz) · [原六拍开发结果](../interior-tilt6/README.md)

## 复算

从仓库根目录运行。提取视频需要本地已有的原始采集目录；求解使用 CPU MuJoCo、CUDA MJWarp。绘图和球径检查使用带 SciPy 的系统 Python。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
study=experiments/2026-12-02-retention
out=/tmp/so101-right-takeover-reproduction
for script in right_observation fit_right_segments refit_right_falls; do
  .venv/bin/python "$study/$script.py" --out "$out" || exit 1
done
/usr/bin/python3 "$study/right_side_paths.py" --out "$out"
for script in check_right_transfer refine_three_paths fit_right_servo train_right_stroke; do
  .venv/bin/python "$study/$script.py" --out "$out" || exit 1
done
.venv/bin/python "$study/train_right_stroke.py" --out "$out" --check
.venv/bin/python "$study/check_right_axes.py" --out "$out"
.venv/bin/python "$study/check_right_axes.py" --out "$out" --combined
.venv/bin/python "$study/check_right_axes.py" --out "$out" --combined --original
.venv/bin/python "$study/train_right_decision.py" --out "$out"
.venv/bin/python "$study/train_right_decision.py" --out "$out" --check
.venv/bin/python "$study/train_right_decision.py" --out "$out" --development
.venv/bin/python "$study/check_right_decision_transfer.py" --out "$out"
.venv/bin/python "$study/check_printed_quiet.py" --out "$out" --fit "$out/three-fit.json"
/usr/bin/python3 "$study/check_side_distance.py" --out "$out"
/usr/bin/python3 "$study/plot_right_transfer.py" --out "$out"
/usr/bin/python3 "$study/summarize_right_takeover.py" --out "$out"
~~~
