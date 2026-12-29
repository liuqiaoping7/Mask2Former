# 为什么 1080p 双眼合批没有加速

[双目整帧基准](README.md)继续使用 CUDA event 和墙钟时间判断是否提速。这里用原来的 TensorRT FP16 计划，检查 768×1344 下实际发射的 GPU 内核。B1 的耗时均合计左右两次调用，B2 为一次双眼调用。

## 1. Swin-L 的矩阵分块随层和 batch 改变

下表的 tile 是实际 XMMA 内核名称中的 M×N×K，grid 是**单次发射**的 x×y×z。时间为同一阶段同类内核的累计值，单位 ms/双眼。S1 含 2 个 block，S3 含 18 个。分块和 grid 展示各阶段第一个 block。

| 位置 | B1 tile / grid | B2 tile / grid | B1 → B2 |
| --- | --- | --- | ---: |
| S1 QKV | 256×64×32 / 252×3×3 | 128×128×64 / 1008×2×3 | 0.393 → 0.647 |
| S3 QKV | 128×128×32 / 32×6×3 | 128×256×32 / 63×3×3 | 2.506 → 2.067 |
| S3 输出投影 | 256×128×32 / 16×6×1 | 128×256×32 / 63×3×1 | 0.856 → 0.820 |
| S3 MLP fc1 | 128×128×32 / 32×24×1 | 128×256×32 / 63×12×1 | 3.372 → 3.109 |
| S3 MLP fc2 | 256×128×32 / 16×6×1 | 128×256×32 / 63×3×1 | 2.883 → 3.074 |

S3 的输出投影在 B1 实际只发射 96 个线程块，旧估算用统一的 128×128 tile 算出 192 个。B2 增至 189 个，但双眼耗时只下降约 4%。QKV 的 4032 行变为 8064 行，tile 宽度也从 128 增至 256，线程块数从 576 变成 567，每块线程数从 128 增至 256。不能用 batch 翻倍直接推算并行度或 SM 占用率。

S1 的情况相反。Q、K、V 各宽 192，B1 每段正好 3 个 64 列 tile，B2 每段需要 2 个 128 列 tile，末块只有 64 列有效。这提示有尾块浪费。分块、流水级数和实现同时改变，无法把全部耗时差单独归因于尾块。

## 2. TensorRT 融合变化和内核耗时

| 内核组（ms/双眼） | B1 | B2 | B2 − B1 |
| --- | ---: | ---: | ---: |
| backbone GEMM，含 implicit GEMM | 14.036 | 13.701 | −0.335 |
| backbone 的 __myl 生成内核 | 2.453 | 3.022 | +0.569 |
| backbone 注意力 | 2.187 | 2.344 | +0.157 |
| pixel decoder 的 __myl 生成内核 | 1.642 | 2.107 | +0.465 |
| pixel decoder MSDA 采样 | 2.512 | 2.540 | +0.028 |
| transformer decoder 注意力 | 1.918 | 1.266 | −0.652 |
| transformer decoder GEMM | 1.124 | 0.800 | −0.324 |

Backbone 的 GEMM 总体有收益，但被生成内核（包括归一化、变换等）和注意力抵消。对照 480×640 的一次跟踪，backbone GEMM 从 6.662 降到 5.515 ms，生成内核只增加 0.209 ms。小输入能保留更多收益。

Pixel decoder 有一处可定位的差异。详细引擎的 B1 六层都将 linear2、残差加法与 norm2 合在同一个 fusion 层，B2 仅末层保持融合。原引擎也能看到前五层在 B2 的 GEMM 后各多一次 AddCastMean… 内核。前五组 linear2 到 norm2 的合计从 **0.562 增至 0.808 ms**。MSDA 采样本身只增加约 0.028 ms。建议优先验证这五处融合和数据布局，不能把整个 pixel decoder 的回退都算给 MSDA。

**证据范围**。torch.profiler 用 CUPTI activity 采集真实左右眼。每轮预热 5 次再记录 20 次，以发射关联 ID 排序，按位置取内核耗时中位数、分组求和，最后取三轮中位数。按名称依次匹配 mha、gemm、deformable、__myl，其余归 other。表中只列部分组。内核有重叠和发射间隙，时间不能直接相加还原整帧。各段单独跟踪用于识别完整双眼序列中的边界，脚本逐项核对名称、grid、block。

原计划未保存详细 tactic 元数据。在独立目录复制 timing cache，按相同 profile 重建 DETAILED 版本。五个计划的内核名称、grid、block 序列全部吻合。B1 backbone 原计划 238 次发射，重建 240 次，按顺序匹配 231 次。上表的分块、grid 和耗时直接来自原计划，重建计划只辅助解释对应层。没有强制替换单一 tactic 的消融实验。

## 3. L2 命中率仍未测得

Nsight Compute 2025.1.1 在实际 B2 推理中返回 ERR_NVGPUCTRPERM。本机驱动 RmProfilingAdminOnly=1，当前进程无相应权限。没有可报告的 L2 命中率或 DRAM 字节数。

另做阶段间缓存敏感性实验。每次对 256 MiB 独立数组执行相同总量的读改写，将其中 0 / 8 / 64 / 128 / 256 MiB 移到上游和目标引擎之间，其余放到上游之前。随机顺序，每档预热 5 次、计时 40 次，三轮取中位数。只用 CUDA event 计目标引擎，B1 只用左眼，下面单位为 ms/调用。

| 目标 | 0 | 8 | 64 | 128 | 256 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| pixel decoder B1 | 3.853 | 3.842 | 3.873 | 3.917 | 3.877 |
| pixel decoder B2 | 8.833 | 8.825 | 8.890 | 8.981 | 8.905 |
| transformer decoder B1 | 1.797 | 1.801 | 1.842 | 1.837 | 1.843 |
| transformer decoder B2 | 2.904 | 2.926 | 2.963 | 2.975 | 2.962 |

从 0 到 256 MiB，pixel decoder B2 变化约 +0.8%，各档不单调。这项实验只扰动引擎入口的缓存状态，无法保证完全驱逐，也不能判断引擎内部的缓存复用。尚无证据支持“L2 命中率下降是主要原因”。

## 4. 提高持久 L2 预算能否让 B2 变快

对三个 TensorRT 执行上下文设置相同的 `persistent_cache_limit`，同时向 CUDA 请求三者之和的持久 L2 容量，读回驱动实际限额。每次换档先重置持久标记，预热 8 对，CUDA event 测 40 对，三轮打乱档位顺序。测试共享 arena 双眼推理，不开 CUDA Graph。下表为 [各轮 p50](l2.csv) 的中位数。

| 每段 TensorRT 上限（MiB） | 0 | 1 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 读回上限（MiB） | 0 | 4.5 | 13.5 | 27 | 49.5 |
| B1 双眼（ms） | 30.49 | 30.61 | 30.31 | 31.11 | 31.40 |
| B2 双眼（ms） | 31.16 | 31.15 | 31.20 | 31.70 | 32.76 |

相对两项均设为 0 的对照，每段 16 MiB 时 B2 多用 1.60 ms（+5.1%），小预算也没有稳定的加速。测试进程启动时 CUDA 上限为 13.5 MiB，TensorRT 默认每段 0，表中 0 档专门关闭了两者。脚本退出前恢复 CUDA 限额，生产代码保留系统默认值。这是两项设置共同变化的敏感性测试，读回上限不代表实际占用量或命中率。

## 复现

在 qnn/sbs_portrait 下运行。D 指向新目录，保留原计划，详细重建需要项目权重和 trt_timing.cache。每次跟踪的原始 Chrome trace 保存在对应输出目录。

```bash
source ../../.sbs4090d/env.sh
D=$(mktemp -d)
args=(--frame "$W/frames/0001.jpg")
for r in orig orig2 orig3; do
    python prof/batch_diag.py "${args[@]}" --out "$D/$r" --iters 20
    python prof/batch_diag.py "${args[@]}" --out "$D/$r" --pressure --iters 40
done
python prof/batch_diag.py "${args[@]}" --out "$D/detail" --rebuild
python prof/batch_diag.py "${args[@]}" --out "$D/detail" --plans "$D/detail/weights" --iters 20
python prof/batch_diag.py "${args[@]}" --out "$D/small" --profile small --iters 20
python prof/batch_diag_summary.py "$D" > "$D/summary.json"
for i in 1 2 3; do
    python prof/batch_l2.py "${args[@]}" --seed "$i" --out "$D/l2-$i.json"
done
```

具备 GPU 性能计数器权限后，在相同环境采集两个 batch 的 sbs 区间。按内核组汇总命中率时使用 sector 数加权，B1 已包括两眼。避免把 Nsight 的 replay 时间当作帧延迟。

```bash
for b in 1 2; do
    "$W"/diag/nsight/opt/nvidia/nsight-compute/*/ncu --nvtx --nvtx-include 'sbs/' \
        --cache-control none --clock-control none --csv --page raw --log-file "$D/b$b.csv" \
        --metrics lts__t_sector_hit_rate.pct,lts__t_sectors.sum,dram__bytes_read.sum,dram__bytes_write.sum \
        python prof/batch_diag.py "${args[@]}" --out "$D" --ncu "$b"
done
```
