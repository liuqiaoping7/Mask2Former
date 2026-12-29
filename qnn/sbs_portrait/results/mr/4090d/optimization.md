# 4090 D 上的 1080p 双眼推理优化

本次在同一台 RTX 4090 D 和 i9-14900KF 上复用 [原始测试](README.md) 的输入、FP16 计划、预处理和工作分辨率。全程合批对照沿用 `9124f88` 引入的 `--batch-eyes`。默认仍为逐眼处理、四路自适应几何。新选项只涉及 Python 的优化流水线，无需修改已有引擎。每个延迟都对应一对眼。

**整帧推荐逐眼 + 六路几何 + GPU 视差校验 + CUDA Graph**。p50 从 48.55 降至 38.77 ms（−20.1%），按 p50 折算从 20.60 提升至 25.80 fps。需要保留全程 B2 时，同一组优化把整帧从 48.32 降至 39.31 ms（−18.6%）。只做模型推理时，末级合批加 CUDA Graph 最快，为 29.52 ms。

[纯模型逐轮记录](engines.csv) · [整帧逐轮记录](end-to-end.csv) · [GEMM、融合与缓存验证](diagnosis.md)

## 纯模型

[内核跟踪](diagnosis.md)显示，Swin-L 的部分 GEMM 从合批受益，但第一阶段 QKV、生成内核和注意力变慢。Pixel decoder 的前五层还失去了 linear2 和归一化的融合。末级 Transformer decoder 的注意力和 GEMM 都能提速。因此测试三种推理顺序，另对每种顺序分别开关 CUDA Graph。

| backbone / pixel decoder / transformer decoder | 普通 p50 / p95（ms） | CUDA Graph p50 / p95（ms） | 共享 arena（MiB） |
| --- | ---: | ---: | ---: |
| 1 / 1 / 1，逐眼 | 31.52 / 32.04 | 30.11 / 30.58 | 278.1 |
| 2 / 2 / 2，全程合批 | 31.50 / 31.89 | 30.80 / 31.15 | 603.1 |
| 1 / 1 / 2，仅末级合批 | 30.65 / 31.19 | **29.52 / 30.00** | 422.4 |

- `--batch-decoder` 依次执行左眼前两段、右眼前两段、双眼末段。每只眼的 pixel decoder 直接写入末段四个输入各自的对应切片。右眼 backbone 的临时空间避开已写好的左眼特征，省去显式拼接。与 `--batch-eyes` 互斥。
- `--trt-graph` 将 TensorRT 提交序列录成 CUDA Graph。每次将新输入复制到固定地址并重放。逐眼模式每对眼重放两次。图只保留当前形状，分辨率变化会重新捕获，适合固定尺寸视频。这两个开关都需要默认开启的 `--trt-arena 1`。
- 使用与原基准相同的首帧，双眼分别缩至 768×1344。用 CUDA event 直接测共享 arena 的完整双眼调用，包含图重放前的设备内输入复制，排除建图、输出复制和后处理。每轮打乱六种配置的执行顺序，预热 8 组、计时 100 组，报告三轮分位数的中位数。前一版用独立引擎分段计时，两表间的微小波动不计入优化收益。
- 仅末级合批省约 0.88 ms，再开图共省 2.00 ms（6.3%）。保持逐眼开图也能省 1.42 ms（4.5%）。全程合批开图比逐眼开图慢约 0.69 ms。重放收益包括发射与调度开销的变化，不能全部归因于某一个 kernel。
- 480×640 另测一轮，同样开图时逐眼、全程合批、只合末段为 13.10、**11.39**、12.71 ms。此尺寸全程合批更有利。切换 480×640 → 544×960 → 480×640 时需要刷新 TensorRT 上下文的工作区需求，否则回到缓存的小布局会触发 `setDeviceMemoryV2` 大小错误。脚本验证了回切、交换左右眼和图重放，混合模式的两眼 logits、masks 与逐眼计算后显式拼接再调用同一 B2 末段的结果完全相同。

## 整帧

在 SVD 0121 前 150 帧（每眼 1920×1080）上交错运行七种配置。每种配置三次独立启动，每次剔除前 20 帧。使用 `official` 等比缩放后补齐，几何分辨率 960×540，OpenCV 线程数 6。墙钟计入 JPEG 预读等待、双眼处理、合成回传与同步，排除 MV-HEVC 解码、预览编码和显示。显卡兼作桌面显示，未锁频。本次收益用同批新测的对照计算，保留原始记录中的 51.97 / 52.21 ms 作为历史数据。

| 方案 | 三轮 p50（ms） | p50 / p95 中位数（ms） | 按 p50 折算 fps | NVML 峰值中位数（MiB） |
| --- | --- | ---: | ---: | ---: |
| 逐眼，默认几何 | 48.29 / 49.90 / 48.55 | 48.55 / 55.53 | 20.60 | 1394 |
| 全程 B2，默认几何 | 49.15 / 48.32 / 47.87 | 48.32 / 54.40 | 20.70 | 1740 |
| 逐眼，六路几何和分批上传 | 43.25 / 43.39 / 41.90 | 43.25 / 49.28 | 23.12 | 1394 |
| 逐眼，六路加 GPU 校验 | 38.97 / 37.99 / 40.68 | 38.97 / 45.41 | 25.66 | 1394 |
| 逐眼，六路加 GPU 校验和图重放 | 38.88 / 38.77 / 38.56 | **38.77 / 45.40** | **25.80** | 1410 |
| 全程 B2，同上 | 39.38 / 38.37 / 39.31 | 39.31 / 45.40 | 25.44 | 1768 |
| 只合末段，同上 | 39.66 / 39.87 / 40.81 | 39.87 / 45.96 | 25.08 | 1592 |

六路几何和提前上传合计省约 5.30 ms，GPU 一致性校验再省约 4.27 ms。加入 CUDA Graph 后整帧只再省约 0.21 ms，小于轮间波动。最后三行的几何耗时中位数分别为 34.36、34.66、35.58 ms，仍长于模型时间。即使纯模型最快，也必须等同一帧的光流和视差，不能据此预期更高帧率。三轮无法可靠区分相近配置的排序，逐眼还有显存和一致性优势。整帧 p50、p95 都尚未达到 30 fps 的 33.33 ms 预算。

- `--geo-threads 6` 让左右 SGBM 和两眼各自前后方向的 DIS 从首帧开始并行，有历史帧后才需要光流。四个 DIS 实例各自维护金字塔。协调线程在各任务结束时立即把结果送上独立的上传流。六路模式的 `geo.parallel` 已包含这些上传提交，不能再加 `geo.upload`。
- `--gpu-lr-check` 在 GPU 上校验原始左右视差的一致性。仍用最近邻、边界复制、1.5 像素阈值，保留无效值。SGBM、DIS 参数和时域滤波均不变。该选项没有将 SGBM 和光流本身搬到 GPU。
- 六路并行会占用更多 CPU 资源。对本来已经由 GPU 限速的机器，保留自适应调度更合适。同步剖析与输出验证另跑，普通异步运行的 `geo.wait` 包含 GPU 同时工作的时间，不能视为 GPU 空闲。

单独开启 `--profile` 时，逐眼分割后等待几何的中位数从 11.54 降至 3.82 ms。CSV 中 `sync=1` 的行只用于分析模块，未纳入整帧对照。

## 输出验证

同一段 150 帧，逐帧读取 `--dump` 保存的 6 个数组。只开六路并行、六路加 GPU 校验和图重放这两种逐眼配置，与默认逐眼的双眼 alpha（FP16）、人物概率（量化 uint8）及硬掩码（布尔）均逐元素相同，0、75、149 帧的全分辨率合成 PNG 逐字节相同。全程 B2 在三项优化前后也得到相同结果。这里比较同一种 batch 策略的优化前后，结论限于保存的精度和帧。`prof/check_post_gpu.py` 对负视差、半像素、无效值和边界复制的测试结果也与 OpenCV 一致。

仅末级 B2 加图重放相对默认逐眼，alpha MAE 为 1.50×10⁻⁵，最差单眼帧 MAE 为 9.91×10⁻⁵，阈值 0.5 时平均 IoU 为 0.999921，最低 0.999333。155,520,000 个工作网格像素中有 142 个绝对差超过 0.1，仅 1 个超过 0.25，位于从 0 计数第 21 帧左眼最右列 (x=959, y=381)，alpha 从 0.44653 变为 0。三张关键帧合成 PSNR 为 79.27 / 72.92 / 77.93 dB。保持末级 B2 后，开启 GPU 校验和图重放前后保存的 alpha 完全相同。以上衡量相对基线的一致性，未使用人工标注。

## 复现

在 `qnn/sbs_portrait` 目录中准备好 [输入、权重和本机引擎](README.md)。`frames` 指向 150 张连续 JPEG。测纯模型时需要两种 batch 的引擎均已构建。

```bash
source ../../.sbs4090d/env.sh
frames="$W/frames"
out=$(mktemp -d)
export OPENCV_FOR_THREADS_NUM=6 OMP_NUM_THREADS=4
for i in 1 2 3; do
    python prof/batch_decoder.py --frame "$frames/0001.jpg" --graphs --seed "$i" --out "$out/trt$i.json"
done
python prof/batch_decoder.py --frame "$frames/0001.jpg" --graphs --profile small --out "$out/trtsmall.json"
python prof/check_post_gpu.py

run_sbs_test() {
    local name=$1
    shift
    python run_pipeline.py --frames "$frames" --bg results/bg_sbs_0045.jpg --profiles 1080p \
        --person-kernel triton --skip 20 --no-preview --out "$out/$name" "$@"
}
for name in b1r1 b2r1 b1sixr1 b1sixlrr1 b1sixlrgraphr1 b2sixlrgraphr1 mixsixlrgraphr1 \
            mixsixlrgraphr2 b2sixlrgraphr2 b1sixlrgraphr2 b1sixlrr2 b1sixr2 b2r2 b1r2 \
            b2sixlrgraphr3 b1sixr3 b1r3 mixsixlrgraphr3 b2r3 b1sixlrgraphr3 b1sixlrr3; do
    flags=()
    if [[ $name == b2* ]]; then flags+=(--batch-eyes); fi
    if [[ $name == mix* ]]; then flags+=(--batch-decoder); fi
    if [[ $name == *six* ]]; then flags+=(--geo-threads 6); fi
    if [[ $name == *lr* ]]; then flags+=(--gpu-lr-check); fi
    if [[ $name == *graph* ]]; then flags+=(--trt-graph); fi
    run_sbs_test "$name" --key-frames '' "${flags[@]}"
done
fast=(--geo-threads 6 --gpu-lr-check --trt-graph)
run_sbs_test ref_profile --profile --key-frames ''
run_sbs_test fast_profile --profile --key-frames '' "${fast[@]}"
run_sbs_test mixed_profile --profile --key-frames '' "${fast[@]}" --batch-decoder
run_sbs_test ref --dump
run_sbs_test fast --dump "${fast[@]}"
run_sbs_test b2 --dump --batch-eyes
run_sbs_test b2fast --dump "${fast[@]}" --batch-eyes
run_sbs_test mixed --dump "${fast[@]}" --batch-decoder
python eval_alpha.py --frames "$frames" --run "$out/mixed" --ref "$out/ref"
python - "$out" <<'PY'
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
for original, optimized in [("ref", "fast"), ("b2", "b2fast")]:
    for i in range(150):
        path = f"dump/{i:04d}.npz"
        with np.load(root / original / path) as a, np.load(root / optimized / path) as b:
            for k in ("aL", "aR", "pL", "pR", "hL", "hR"):
                np.testing.assert_array_equal(a[k], b[k])
    for i in (0, 75, 149):
        path = f"key_{i:04d}.png"
        assert (root / original / path).read_bytes() == (root / optimized / path).read_bytes()
PY
```
