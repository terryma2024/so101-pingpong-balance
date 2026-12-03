# MJWarp 与原生 MuJoCo 的 112 世界训练对照

硬件为 i9-13900HX 和 RTX 5060 Ti 16 GB。原生 CPU 使用训练器默认的 18 个进程，GPU 使用 MuJoCo Warp 3.17.0 和 Warp 1.20.0。物理积分频率为 480 Hz，控制频率为 30 Hz，位置保护半径为 60 mm。

## 速度

一次计时包含 14 个候选策略乘以 8 个释放场景的重置、物理求解、控制和成绩回传。两端使用相同的策略、随机数和终止条件。平面批次包含常规和重复定位场景，曲面批次包含翘曲和复合扰动，各含四个静止释放和四个带速释放。CPU 进程池跨批次复用。每组后端独占计时，桌面保持正常运行。

| 回合上限 | 释放种子 | 扇面 | CPU 热态中位数 | MJWarp 热态中位数 | 吞吐倍率 |
| --- | ---: | --- | ---: | ---: | ---: |
| 6 s | 17321 | 平面 | 1.793 s | 0.877 s | 2.04× |
| 6 s | 17321 | 曲面 | 1.499 s | 0.956 s | 1.57× |
| 18 s | 86509 | 平面 | 4.790 s | 2.135 s | 2.24× |
| 18 s | 86509 | 曲面 | 4.361 s | 2.352 s | 1.85× |

每组配置独立计时两轮，每轮先计首批，再计热批次。6 秒组每轮计 5 个热批次，18 秒组每轮计 4 个。表中采用两轮中较短的 CPU 中位数和较长的 MJWarp 中位数。首批包含进程初始化或 GPU 图构建，还受磁盘内核缓存影响。首批用时、所有重复和逐释放成绩见[最终计时](timings.json.gz)。优化凸包筛选前的两轮 GPU 计时另存于[中间版本计时](intermediate-timings.json.gz)。

## 训练结果

原生 CPU 与 MJWarp 分别从相同的三个初始随机种子训练 12 代。每个种子、每代评估 14 个候选策略，每个候选使用 28 个释放场景。两端使用同一训练日程、奖励和精英选择规则，优先按低位停令次数排序。每端保留第 12 代全部三份策略。[训练曲线与检查点](training.json.gz)

两个评测器各用同一组 320 个新释放条件评估六份策略，共 3,840 个回合。释放种子由固定种子 3921047 生成，覆盖五类场景的静止和带速释放。平均留球时间按 60 秒封顶。配对差值为 MJWarp 训练策略减去 CPU 训练策略。95% 区间用 10,000 次配对自助抽样估计，按训练种子和十个释放分层重采样。预设等效范围为平均留球时间 ±1.8 秒、60 秒成功率 ±3 个百分点；两项区间同时包含零且均落在各自等效范围内即通过。[逐回合成绩与统计结果](heldout.json.gz)

| 评测器 | 指标 | CPU 训练 | MJWarp 训练 | 配对差值及 95% 区间 |
| --- | --- | ---: | ---: | --- |
| 原生 CPU | 平均留球时间 | 49.934s | 49.746s | -0.188 s［-0.920, +0.432］ |
| 原生 CPU | 留满 60 秒 | 82.50% | 81.98% | -0.52 个百分点［-1.88, +0.73］ |
| MJWarp | 平均留球时间 | 48.905s | 48.971s | +0.066 s［-0.345, +0.497］ |
| MJWarp | 留满 60 秒 | 80.73% | 80.83% | +0.10 个百分点［-0.94, +1.15］ |

四项均通过。两个评测器中，两组策略的低位停令均为 0 次。这些区间描述本次三个训练种子在指定仿真释放分布上的平均差异。逐种子、分场景成绩可在逐回合结果中查看。

## 复算

在仓库根目录运行。下例复现 18 秒曲面组。6 秒组使用种子 17321 和 5 次热态重复。

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
study=experiments/2026-12-02-retention
for backend in cpu mjwarp; do
  .venv/bin/python "$study/benchmark_population.py" --backend "$backend" \
    --surface curved --horizon 18 --seed 86509 --repeats 4 --out "/tmp/timing-$backend.json"
done
for backend in cpu mjwarp; do
  .venv/bin/python -m sim.train_retention_pulse --robust --backend "$backend" \
    --workers 18 --out "/tmp/train-$backend"
done
for backend in cpu mjwarp; do
  .venv/bin/python "$study/check_backend_training.py" --cpu /tmp/train-cpu \
    --mjwarp /tmp/train-mjwarp --evaluator "$backend" --out "/tmp/quality-$backend.json"
done
```
