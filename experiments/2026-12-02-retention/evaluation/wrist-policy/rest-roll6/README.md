# 从静止起滚到四瓣扇面的右瓣停驻

在同一装夹的两条历史录像中，更早回程（EARLY）的球越过扇尖，更晚回程（STEP）的球在右瓣停住。两者的动作前坐标相差约 5 mm。本轮从第一条指令前 0.40 s 开始，初始球心取此前 0.50 s 侧视观测的中位数，依据静止画面设初始平动和自旋为零。完整回放实测滚转与俯仰编码器。主动制动另在可接手的时刻开始，只使用届时可得的腕视和寄存器。所有主动控制成绩均来自仿真。[静止前缀和实测轨迹](rest-tracks.json) · [冻结控制器](approach-policy.json)

## 修正 STEP 自旋与摩擦推断

腕视图像中，球经过固定夹爪时，黑色爪尖与橙色球的交界也会被原颜色筛选当作印字。以同段录像 2.1–2.8 s 的独立帧标出持续较暗的夹具区域，在边缘外再留出光流窗口的半宽。参考帧里的球位于别处，制作用于标记夹爪的掩模时还剔除了橙色邻域。对每个拟合同时比较三种对留出帧的预测：球面旋转、球心移动但球不转、特征停在固定像素。移动录像的旋转拟合须比两种对照均少至少 0.65 像素误差，与前后向跟踪容差一致。

| 录像和曝光区间 | 遮挡前后点对数 | 遮挡后旋转拟合 / 固定像素误差 | 可用约束 |
|---|---:|---:|---|
| STEP，0.90–1.30 s | 50 → 1 | 点对不足 | 撤回原先 −3.82 和 −3.59 rad/s 的法向自旋 |
| 另一次腕动掉球，接手前 −0.31 至 −0.04 s | 37 → 37 | 0.87 / 3.08 px | 扇面坐标下初始角速度为 (−0.89, 1.19, 0.06) rad/s |
| 静腕右推，接手后 0.82–1.13 s | 30 → 16 | 2.83 / 3.98 px | 只约束该短段，接手瞬间角速度仍未知 |

STEP 有 49 对旧特征至少一端落在遮挡区。遮挡前，固定像素对照误差仅 0.28 px，旋转拟合为 1.30 px。上一轮借自旋支持的低扭转摩擦和局部滑区降为参数敏感性假设。四条旧录像也已重算轮廓和印字；腕动掉球的起始角速度仍可用于历史复演。[点对叠图](ink-audit.jpg) · [逐段误差](ink-audit.json) · [两条回程的所有时段](moving-spin.json) · [其他录像各时间窗](measured-spin.json)

## 两条整段轨迹对曲面的约束

实球在 STEP 的最后 33 帧停在右侧 81.9 mm、向尖端 18.5 mm 附近。原本通过九段实录时间检查的基准曲面从静止启动时，在两段录像上都把球留在扇心附近。下表的回程误差是首次指令后 0.6–1.4 s 的二维球心均方根误差。离面时间以首次指令为零点；录像结束时仍有支撑按截尾处理。早于观测离面时，对离面后的位置计 120 mm 惩罚，只计入汇总误差，轨迹图在离面处截止。

| 曲面和约束 | EARLY 回程误差，CPU / GPU | STEP 回程误差，CPU / GPU | STEP 之后的结果 |
|---|---:|---:|---|
| 历史基准 opt-6-43 | 33.0 / 33.0 mm | 28.7 / 28.7 mm | 两端均留在起点附近 |
| 609 个候选，按 EARLY 和右推选出 rest-425 | 6.4 / 3.5 mm | 28.2 / 28.0 mm | STEP 整条录像留出，晚段误差仍为 79.0 / 78.5 mm |
| 2,062 个中央坡度、曲率与阻力候选，两条回程共同拟合，选出 1801 | 6.6 / 5.1 mm | 5.9 / 3.7 mm | CPU 留到末帧，晚段误差 11.2 mm；GPU 在动作后 2.39 s 离面 |

两段共同拟合后的 STEP 属于训练录像。1801 在 EARLY 的 CPU/GPU 离面时刻分别为动作后 3.66/2.49 s，实录范围为 4.64–4.94 s。在以不同起始时刻复演的九段历史检查中，1801 错过了右推、静置等项目。原基准通过了这些时间判据。[球心逐帧对照图](from-rest-paths.png) · [EARLY 训练与 STEP 留出](rest-check.jsonl.gz) · [两段共同拟合](excursion-fit.json) · [两后端完整轨迹](excursion-paths.jsonl.gz) · [历史逐项检查](excursion-archive.json)

用侧视扇面印花独立恢复相对倾角。动作后 0–1.45 s 内，编码器刚体角与侧视倾角在 EARLY 的滚转、俯仰均方根差为 0.117°、0.092°，STEP 为 0.050°、0.093°。把侧视倾角增量换算为等效腕运动，1801 在 STEP 的 CPU 晚段误差为 13.0 mm，GPU 仍在动作后约 2.4 s 离面。这项离线对照只替换两个转角，未直接施加平移或材料变形。[逐轴角差](fan-angles.json) · [光学角回放](fan-optical-paths.jsonl.gz)

在 11 个历史时间合格曲面上另试 500 个中央低滚阻区，保留原滑动与扭转摩擦。按双后端整段误差排名第一的 138 仍通过九段历史检查，两条从静止回放的球都留在原地附近。该变体在这两条录像上没有可用的起滚改进。[候选、选参及判据](central-fit.json) · [完整轨迹](central-paths.jsonl.gz)

在 1801 的中央曲面上组合 64 种右瓣浅凹、原外圈与零深度细分外圈，CPU 筛选后复核 10 种几何。原先按停驻短段拟合的浅凹 55 在 STEP 上使 CPU 留到末帧，GPU 在 2.34 s 离面。综合两条整段、两个后端，得分最好的是零深度细分外圈。其 STEP 晚段 CPU 误差为 6.8 mm，GPU 在 2.48 s 离面，且 CPU 将 EARLY 的真实掉球预测成了留在扇面上。CPU 将滚阻更新间隔从每 4 个子步缩到每个子步后，原外圈的 STEP 仍留到末帧；单凭这一更新频率无法重现 GPU 掉球。[整段外圈对照](lobe-from-rest.jsonl.gz) · [外圈历史约束](lobe-from-rest.json) · [子步对照](contact-cadence.jsonl.gz)

## 双腕在新扰动上的留存

用 STEP 的侧视球心与实测滚转目标建立沿右瓣路线的参考位置和球速。候选只从当前腕视位置、速度、图像年龄和目标寄存器产生两轴修正。56 套参数先在 CPU 筛选，再用双后端的分组留存和独立的 36 个困难开发起点选择。选中原合并策略。右瓣路线修正未取得稳定增益。[参考轨迹与选参](approach-fit.json) · [双后端训练记录](approach-train-paired.jsonl.gz)

冻结后换种子，每个曲面按两条真实回程各取 8 个仿真起点。两条真实释放在训练时均已见过。每对策略共享完全相同的相机、滚转驱动历史、初速和自旋。下表是各后端留满 300 s 的次数。

| 曲面 | 每端起点 | 维持接手目标，CPU / GPU | 合并双腕，CPU / GPU |
|---|---:|---:|---:|
| 两个历史时间合格曲面 | 32 | 7 / 0 | 19 / 12 |
| 另一个整段拟合候选 1833，历史复核未通过 | 16 | 9 / 3 | 12 / 9 |
| 三个曲面合计 | 48 | 16 / 3 | 31 / 21 |

通用联合困难带速的原开发格与新种子分别留满 60 s **49/72、51/72**，低位锁存均为零。原开发门槛为每个困难格至少 58/72。本次 300 s 复核测的是录像派生起点上的仿真留存。[冻结后输入](approach-held.json) · [逐个起点](approach-long.jsonl.gz) · [留存汇总](summary.json)

## 复算

从仓库根目录运行。原始视频使用系统 Python 的 OpenCV 和 SciPy，仿真使用项目虚拟环境及现有 CUDA 设备。新结果可以写入独立目录。

~~~sh
s=experiments/2026-12-02-retention
old="$s/evaluation/wrist-policy/moving-roll6"
out=/tmp/so101-from-rest
mkdir -p "$out"
export PYTHONPATH=.:$s OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 "$s/moving_spin.py" --inputs "$old" --out "$out"
/usr/bin/python3 "$s/rolling_video.py" --out "$out"
/usr/bin/python3 "$s/measure_printed_spin.py" --out "$out"
/usr/bin/python3 "$s/audit_return_ink.py" --out "$out"
for job in check_return_spin check_spin_transfer train_return_contact check_local_contact_control fit_rest_return fit_paired_excursion check_fan_motion fit_central_resistance check_excursion_lobe train_recorded_approach; do
    .venv/bin/python "$s/$job.py" --out "$out" || exit 1
done
.venv/bin/python "$s/train_recorded_approach.py" --check --out "$out"
/usr/bin/python3 "$s/report_rest_return.py" --out "$out"
~~~
