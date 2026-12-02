# 从静止复演两次腕部回程，再比较双腕接手

EARLY 与 STEP 是同一次装夹中的两次真实释放。EARLY 的球从右瓣折向扇尖，最后一次可见球心约在 (28, 96) mm，离面发生在动作后 4.64–4.94 秒。STEP 的球停在右瓣，最后可用球心在动作后 6.05 秒。这里用两段录像、编码器和腕视记录约束 MuJoCo，再从当时控制器可用的观测比较滚转与俯仰控制。所有主动接手及 60、300 秒留存结果均来自仿真。腕视达到 40 mm 仍停止下发动作，物理积分继续到掉球或截尾。[原始记录索引和观测重建](../moving-roll6/README.md)

**从录像中的静止球位和实测腕动开始，同一个扇面与滚阻参数在两端都复现了两种结局。** EARLY 实录在 4.64–4.94 秒离面，CPU MuJoCo 在 4.76 秒、GPU MJWarp 在 4.91 秒离面；STEP 两端均留到 6.09 秒。最终候选在 EARLY 的晚段球心误差为 5.4/15.2 mm，在 STEP 为 8.2/11.5 mm。GPU 对 EARLY 的时间判断落在实录区间，但在实录最后一次看见球时，模拟球心仍在 (43, 80) mm，实录约为 (28, 96) mm。两段录像都用于选参，历史手推、抬腕和静腕起滚仍有失配。[最终曲面与滚阻](terminal-fit.json) · [按帧复演](terminal-paths.jsonl.gz) · [历史判据](terminal-archive.jsonl.gz)

![实录与两种求解器在四瓣扇面上的球心轨迹](cross-lobe-paths.png)

## 静止起滚和扇尖轨迹

在中央高度场和四个外瓣之间建立共用边界顶点，使同一处等效高度能跨过右瓣与扇尖交界。先从侧视轨迹提取 22 个腕已停稳的 0.30 秒短段，相邻起点交替分给拟合与检查。各短段从相机估计的球位、速度出发，自旋按纯滚动假设。试过 43 组连续高度修正，对其中 6 组做 CPU MuJoCo 与 GPU MJWarp 配对。短段最佳候选让 EARLY 训练位移误差从 7.75/7.71 降至 0.43/0.44 mm，但其交错检查段的误差从 2.19/2.16 变为 2.31/2.32 mm。检查段仍来自同一录像，时间窗也有重叠。[短段初态](optical-shots.json) · [曲面和短段拟合](surface-fit.json)

再用完整编码器记录，把球从动作前的静止位置放回同一扇面。比较四种外瓣曲面上的 1,664 个中央参数组合，44 个入围组在两端复演。选中的 21/394 将两段实录共同用于拟合，所得局部起伏只表示一种接触模型。下表采用动作后 2.4 秒起可见帧的二维球心均方根误差，顺序为 CPU / GPU；仿真提前掉球后每个剩余观测帧计 120 mm。[中央参数](twist-fit.json) · [逐帧预测](twist-paths.jsonl.gz)

| 从静止开始 | EARLY 晚段误差 | STEP 晚段误差 | EARLY 的预测结局 |
|---|---:|---:|---|
| 细分网格上的原曲面 | 49.1 / 59.4 mm | 2.7 / 7.0 mm | 两端均留住 |
| 修正中央起滚方向 | 11.6 / 26.3 mm | 8.2 / 12.3 mm | 两端均朝扇尖移动，随后停下 |
| 再拟合从右瓣开始的扇尖坡度，候选 84 | 12.7 / 58.3 mm | 8.2 / 12.3 mm | CPU 留住，GPU 在 4.19 秒离面 |

三行中 STEP 均留到 6.09 秒。候选 84 是按末段位置和掉球时间加权选出的，GPU 提前掉球增加了其逐帧误差。候选 84 在历史手推、抬腕掉球和静腕起滚检查中仍有失配。原时间合格模型继续用于控制器的跨模型检查。[扇尖坡度筛选](tip-fit.json) · [历史判据逐例复演](tip-archive.jsonl.gz)

侧视印花随扇面的运动也提供了独立于球心的检查。从动作前参考帧跟踪印花，避开球和夹爪，用空间留出的印花像素检验刚体位姿和六个平滑形变参数。加上形变后，动作期间留出残差由 EARLY 的 0.28 增至 0.29 像素，STEP 的 0.21 增至 0.23 像素（按各折点数合并的均方根）。因此继续采用静态等效曲面。该检验对细小形变的分辨率受单侧相机和遮挡限制。[分段印花残差](print-flex.json)

最终候选 11 对初始球位仍很敏感。保持原腕动与坡度，只换动作前静止段的球位估计，用中位数和五个单帧位置各跑一次。EARLY 的 CPU 六次都掉球，其中三次落在实录时间窗；GPU 四次掉球，其中两次落在窗内。STEP 在 CPU 留到 6 秒五次，GPU 六次。中位数及单帧来自同一静止段，其中一个单帧与中位数足够接近，所得时间相同，六个数不能视为独立试验。最终曲面在三次历史尺测摆放的测线误差依次为 1.61、1.03、0.45 mm。[放球位置、腕动、坡度的全交叉](terminal-crossed-releases.jsonl.gz) · [三个摆放的尺测复核](ruler-check.json)

## 真实前缀下的接手

对每段录像取三个合规接手时刻，把被动仿真从静止积分到实际腕视到达时刻，扣除扇面的线速度与角速度，估算相对自旋。六个接手点在两端都有支撑，尖向转轴分量约为 2.4–4.3 rad/s。模拟球位与相机间还有 5–11 mm 差异。分别用相机估计和仿真得到的平面位置、速度接手，两种方式都用仿真自旋并重新建立法向接触。控制器只收到截至接手时已到达的腕视和寄存器记录。[接手时的状态](handoff-kinematics.json) · [逐例输入](handoff-inputs.json)

在 21/394 上，每种方式有 12 个条件（两次释放 × 三个接手时刻 × 两种自旋来源）。下表为留满 60 秒的次数，每格顺序为 CPU / GPU。

| 初始球位和速度 | 固定腕目标 | 原双腕 | 新的短时俯仰保持 |
|---|---:|---:|---:|
| 相机估计 | 8 / 8 | 12 / 8 | 12 / 8 |
| 被动仿真 | 6 / 6 | 10 / 10 | 9 / 9 |

两条原轨迹、不同求解器和不同初值重复使用同一次释放，不能把 24 个反事实当作 24 次独立的真机试验。[60 秒完整接手结果](handoff-60.jsonl.gz)

## 腕视策略训练

在两条回程训练记录、历史时间合格的曲面和两批通用困难释放上，比较保持滚转或俯仰目标 4、10、22 拍的六种变体与原双腕。冻结规则为首帧可用、帧龄至多 0.20 秒且外推向右位置至多 14 mm 时，前 22 拍保持普通俯仰目标，滚转继续工作。已触发的俯仰脉冲保留原动作。[训练比较](axis-fit.json) · [策略配置](axis-policy.json)

| 60 秒通用困难带速释放 | 原双腕留满 | 俯仰保持留满 |
|---|---:|---:|
| 原 dev6 | 49/72 | 49/72 |
| 种子 574711 | 50/72 | 51/72 |
| 种子 825631 | 50/72 | 52/72 |
| 种子 317249 | 53/72 | 55/72 |

三组新种子的逐例变化为新留满 6 个、失去 1 个，低位锁定从 2 次降至 0 次。原 dev6 的其余 648 个释放中，曲面扰动带速格由 57/72 增至 59/72，其余八格的留满结果逐例相同。原 dev6 全部 720 个释放合计 664→666 个留满。历史留出曲面的 32 个回程扰动中，两策略均在 CPU/GPU 留满 300 秒 20/14 次。上一轮右瓣曲面的 16 个条件中，两策略均为 14/14 次。静腕历史 32 个条件留满 60 秒均为 11/14 次。原困难格的 58/72 门槛仍未达到。[开发结果](axis-dev.jsonl.gz) · [其余九格](axis-other.jsonl.gz) · [300 秒历史回程](axis-held-legacy.jsonl.gz) · [300 秒右瓣回程](axis-held-corridor.jsonl.gz)

## 局部扇尖曲面和接手条件复查

在靠近扇尖的区域，沿 EARLY 末段的实测行进方向拟合局部低槽，比较 112 组参数。CPU 排名第一的候选 7 在 4.83 秒掉球，EARLY 晚段误差为 5.2 mm，STEP 继续留到 6.09 秒。同一候选在 GPU 上停在扇尖前，晚段误差为 26.3 mm。按两端加权得分选出的候选 31 在 GPU 上 4.25 秒掉球，CPU 留住。为了检验这种分歧是否来自右瓣减速，在候选 7 的固定曲面上另行比较右瓣局部滚阻和运动滚阻。[局部曲面参数](late-fit.json) · [两端逐帧预测](late-paths.jsonl.gz)

固定 CPU 时间合格的局部曲面，先试 512 个右瓣滚阻组合，其中 134 个用 GPU 复核。候选 25 使 CPU/GPU 都预测 EARLY 掉球，但时间分别为 4.70/5.21 秒。围绕四个入围组合再试 529 个，并用两种 GPU 批次大小复查末轮候选。选出的 192 在两条录像单独成批时为 4.73/5.17 秒。最后固定这组滚阻，仅调整终端坡度的起点、宽度和斜率。25 个候选中只有 11 同时通过两端 EARLY 的实录区间并让 STEP 留到复演结束，其坡度从尖向 62.15 mm 开始平滑变化。[首轮滚阻](contact-fit.json) · [缩小范围后的滚阻拟合](refined-contact-fit.json) · [最终 25 组逐帧轨迹](terminal-paths.jsonl.gz)

用三个历史摆放姿势的尺读数复核曲面。每次摆放单独用四个外侧点消除刚体平面，再比较中央与正负 40 mm 的三点。21/394 在尖低、右低、左低三条测线上与实测的均方根差分别为 1.63、1.01、0.47 mm；细分原曲面为 1.60、1.01、0.45 mm。三次摆放和录像接手时的装夹姿态不同。[逐点高度和残差](ruler-check.json)

用实录的两个放球位置、两种腕动和两组光学坡度偏差做了全交叉；每格还将同一放球静止段中的五个单帧球心代替中位数。曲面 21/394 在 EARLY 原组合的六个重复输入中，CPU 两次掉球、GPU 全部留住；换至坡度候选 84，CPU 四次、GPU 五次掉球，各次均早于实录。STEP 原组合在候选 84 的 CPU 复演中也有一个单帧初值提前掉球。位置重建的不确定性已经足以改变预测结局。[中央修正的交叉复演](crossed-releases.jsonl.gz) · [坡度候选 84 的交叉复演](tip-crossed-releases.jsonl.gz)

对短时俯仰保持规则再加一项首拍条件，沿用原策略判断滚转已就位的寄存器窗口。编码器距起始位至多 1 计数、目标与编码器相差至多 5 计数时才启用保持。使用两段录像中另外三个接手时刻、另一组电机和相机扰动，在 24 个条件上原策略与加寄存器条件的策略都在 CPU/GPU 各留满 60 秒 19 次。两个此前未用于选参的困难释放种子中，成绩分别从 52/72 到 55/72、53/72 到 53/72，两组均无低位锁定。[带寄存器条件的配置](settled-axis-policy.json) · [换时刻的接手](settled-axis-handoff.jsonl.gz) · [新种子一](settled-axis-new.jsonl.gz) · [新种子二](settled-axis-new2.jsonl.gz)

在原短时保持的三组新种子中，若只数全程未触发停令且留满 60 秒的释放，原双腕和短时保持都是 107/216。其余留满次数，即触发停令后球仍在扇面上的情形，从 46 增到 51。带寄存器条件的两组新种子中，原双腕和新策略留满且全程未停令的次数分别为 72、71；停令后留满的次数分别为 33、37。总留存成绩包含这两种结局。[逐组计数](summary.json)

## 新曲面上的长时留存

在同时复现 EARLY 和 STEP 的最终候选 11 上，用 24 个配对条件复核 60 秒。固定腕目标在 CPU/GPU 留满 9/14 次，原双腕为 18/17，普通俯仰保持为 16/15，增加寄存器条件后恢复到 18/17。按接手位置、速度来源拆开，相机估计的 12 个条件中，固定腕为 6/8，原双腕为 10/8。仿真估计的 12 个条件中，固定腕为 3/6，原双腕为 8/9。[最终模型的配对结果](terminal-handoff-60.jsonl.gz)

在坡度候选 84 上，将同样 24 个接手条件延长到 300 秒。在相机估计球位与速度的 12 个条件中，固定腕目标为 8/8，原双腕和普通俯仰保持都为 12/8（CPU/GPU）。在被动仿真给出球位与速度的另 12 个条件中，固定腕目标为 5/6，原双腕为 9/9，普通俯仰保持为 8/7。使用新的滚阻候选 25 后，在这第二组条件的 60 秒检查中，固定腕目标、原双腕、普通保持、增加寄存器条件的保持分别为 4/6、8/9、6/8、8/9。不同曲面的计数不可直接当作策略收益。[300 秒配对结果](tip-handoff-300.jsonl.gz) · [滚阻候选 25 的 60 秒配对结果](contact-handoff-60.jsonl.gz)

带寄存器条件的策略在原困难格为 49/72，其余九格共 617/648，全开发集合计 666/720。现有原双腕策略继续作为参考策略，新的寄存器条件策略保留作仿真候选。正式集继续封存。[原困难格](settled-axis-dev.jsonl.gz) · [其余九格](settled-axis-other.jsonl.gz)

GPU 的单例差异还做了动作复核。在曲面 21/394 的 24 个初态上，重跑相同大小、相同顺序的批次，固定腕和原双腕的留满结局都复现。带寄存器条件的策略在这次运行中为 17/24，原双腕为 18/24。把原策略复制到两列，两列都是 18/24。再给每一列的原策略和新策略喂入完全相同的腕视与寄存器输入，两列各有 381 拍可发令，均无一拍的腕令或脉冲触发不同，这次两列都是 18/24。该单例差异无法稳定归于策略；双后端重复成功和逐例同输入动作记录更适合判断小收益。[同批次重跑](settled-axis-same-batch.jsonl.gz) · [换列与重复策略](settled-axis-gpu-slots.jsonl.gz) · [逐例同输入动作比较](settled-axis-shadow.json)

## 在最终模型上重新训练回程动作

在曲面 11 和最终滚阻上，用两段录像各三个接手时刻、两种平面初态来源组成 12 个训练条件，交替使用 CPU 和 GPU 的自旋估计。比较含原策略在内的 43 个首段动作配置，CPU 各跑 9 秒，再将 11 个配置在两端各跑 12 秒。仅在首帧球向右滚、滚转目标领先编码器且外推右向位置达到 21 mm 时，选中的配置 36/21 使用两段腕令：前 12 拍的滚转偏置为 +16 计数、俯仰目标 2338，后 20 拍为 +14、2344。原有编码器、腕视触线和目标限幅继续生效。训练条件从 9/7 次留满 12 秒变为 10/7（CPU/GPU）。[训练条件与排序](terminal-policy-fit.json) · [冻结候选配置](terminal-policy.json) · [双后端逐例训练比较](terminal-policy-paired.jsonl.gz)

将冻结的 36/21 移至两个通过原历史时间判据的留出曲面，32 个相同接手条件中，60 秒留满次数从原双腕 20/14 次降到 16/10 次，两端失去相同的 4 个条件，均无新增留满。它们全来自 STEP 的第 1、2 个接手阶段，各跨两个留出曲面，失球时刻为 CPU 4.18–5.81 秒、GPU 2.73–3.04 秒。它在原困难开发格仍为 49/72；两个新种子分别为 55→56/72 和 53→53/72，均无低位锁定。因此保留 36/21 作为单曲面训练结果，原双腕仍是跨曲面对照。[历史曲面复核](terminal-policy-legacy.jsonl.gz) · [原困难格](terminal-policy-dev.jsonl.gz)

冻结策略后，改用每段录像另外三个接手时刻和新种子 937177。12 个条件都在最终曲面上比较相同的条件、30 Hz 指令和 300 秒上限。固定腕为 CPU 4/12、GPU 7/12；原双腕与新训练的 36/21 都为 CPU 7/12、GPU 9/12。300 秒封顶的平均留存时间，固定腕为 101.7/175.5 秒，原双腕和 36/21 都约为 176.5/225.5 秒。此组所有留满样例最终都触发了停令，球随后仍有支撑。一次真实释放提供了多个接手点，此结果描述的是仿真中的干预。[留出条件](terminal-policy-held.json) · [300 秒逐例比较](terminal-policy-300.jsonl.gz) · [汇总与停令计数](summary.json)

## 复现

从仓库根目录运行。仿真使用项目虚拟环境、MuJoCo 3.17.0 与 CUDA MJWarp 3.17.0；印花复核和报告绘图使用装有 OpenCV、SciPy 与 Matplotlib 的系统 Python。脚本读取本实验已归档的参数和状态。印花复核另外需要两段原始侧视视频。

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=experiments/2026-12-02-retention
out="$study/evaluation/wrist-policy/cross-lobe6"
run_study() {
    script=$1
    shift
    .venv/bin/python "$study/$script.py" --out "$out" "$@"
}

run_study fit_cross_lobe
run_study fit_launch_twist
run_study fit_tip_exit
run_study fit_tip_exit --late
run_study fit_return_contact
run_study fit_return_contact --refine
run_study fit_terminal_timing
/usr/bin/python3 "$study/check_print_flex.py" --out "$out"
run_study check_surface_transects
run_study train_return_axis
run_study train_return_axis --check
run_study check_axis_transfer
run_study check_return_momentum --horizon 60
run_study check_return_momentum --distal --horizon 300
run_study check_settled_axis
run_study check_settled_axis --transfer
run_study check_settled_axis --same-batch
run_study check_settled_axis --slots
run_study check_settled_axis --shadow
run_study train_terminal_return
run_study train_terminal_return --transfer
run_study check_return_momentum --contact --horizon 60
run_study check_return_momentum --refined --horizon 60
run_study check_return_momentum --terminal --horizon 60
run_study cross_release_conditions
run_study cross_release_conditions --distal
run_study cross_release_conditions --contact
run_study cross_release_conditions --refined
run_study cross_release_conditions --terminal
/usr/bin/python3 "$study/report_cross_lobe.py" --out "$out"
```
