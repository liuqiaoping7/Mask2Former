# RTX 4090 D · 双眼 batch 对照

1080p 流水线与首轮分割基准基于 `9124f88`，反序测试及小尺寸测试使用本目录同期提交的脚本，从 `qnn/sbs_portrait/` 运行。RTX 4090 D 24 GB（114 SM，兼作桌面显示），i9-14900KF，Ubuntu 24.04，驱动 620.73.04，CUDA 12.8，TensorRT 10.13.3.9，PyTorch 2.8.0+cu128，Triton 3.4，OpenCV 4.11，Detectron2 8b61e10，Python 3.12。未锁频。引擎在本机用默认 builder 设置构建，两组均用 FP16、FP16 中间特征和 TensorRT 内置 MSDA 插件。首次生成计划和加载权重不计时。更换硬件或 TensorRT 版本时使用独立的 weights 目录。

## 后续优化

**[逐项优化与复测](optimization.md)**。同批 150 帧对照中，六路几何、提前上传、GPU 左右视差校验和 CUDA Graph 将逐眼整帧 p50 从 48.55 降至 **38.77 ms**，全程 B2 从 48.32 降至 **39.31 ms**。纯模型用末级合批和 CUDA Graph 最快，29.52 ms/双眼。下面保留最初的逐眼和合批数据，便于复核旧推算。

## 1080p 初测摘要

另见 [GEMM 分块、TensorRT 融合和缓存敏感性实测](diagnosis.md)。

耗时为两眼合计，取三轮中位数。逐眼模式的两次调用串行执行，B2 模式在同一条流中按左、右顺序合批。两种模式的三个引擎均分别构建。

| 指标 | 逐眼 B1 | 双眼 B2 |
| --- | ---: | ---: |
| 分割链 p50 / p95，先测 B1（ms） | 31.39 / 32.07 | 31.49 / 32.18 |
| 分割链 p50 / p95，先测 B2（ms） | 31.19 / 31.91 | 31.50 / 32.03 |
| 整帧 p50 / p95（ms） | 51.97 / 58.20 | 52.21 / 57.97 |
| 共享 arena（MiB） | 278.1 | 603.1 |
| NVML 运行期峰值（MiB） | 1394 | 1740 |

B2 的末级 decoder 省约 0.95 ms，但 backbone 和 pixel decoder 共多用约 1.19 ms（先测 B1）。整帧中位数相差约 0.5%，小于轮间波动。B2 相对 B1 的最终 alpha MAE 为 2.35e-5，平均 IoU 为 0.99986。建议此配置保持默认逐眼模式。

## 输入与计时范围

- 官方 COCO panoptic Swin-L 权重 `model_final_f07440.pkl`，SHA256 `402e8d701a5405655bc80f406a1f541ef108b9800c8c50c0ea411eadca9e37eb`。本机仅在导出 ONNX 时用项目的 `ms_deform_attn_core_pytorch` 做 trace 前向，跳过未用的 Detectron2 COCO C++ 评估扩展。推理时 pixel decoder 中的 6 个 MSDA 均由 TensorRT 插件执行。
- SVD iPhone 0121（CC BY-NC 4.0，来源及下载见 [项目说明](../../../README.md)），取前 150 帧。原视频 SHA256 `deab16eb66c0b2bc4deee062b6e44110782ee4c140d6865d4ca7f838b323e684`。用 PyAV 19.1 的 HEVC 解码器设置 `view_ids=-1`，按相同 PTS 将 view 1（左）与 view 0（右）拼成 3840×1080，OpenCV JPEG 质量 95。首帧 SHA256 `a5295514a478be5c1cc0637bf2566d2e603fbe35ef33609cb4a1086d7a2d9fcb`。项目的 FFmpeg 脚本也可生成 SBS 输入，JPEG 编码差异可能影响像素指标。
- **分割链**沿用旧基准。首帧两眼分别直接缩放至 768×1344，输入常驻显卡。两次 B1 串行调用与一次 B2 交替执行。每轮预热 5 对，再测 100 对。CUDA event 分别记录 backbone、pixel decoder、transformer decoder，B1 各段先加左右眼时间。历史字段 `b1_chain`、`b2_chain` 为各段中位数之和，`pair_ms` 先求每对总耗时再取分位数。输出拷贝和误差计算在计时区间外。
- **Python 流水线**按 official 等比例缩放并补齐到 768×1344，采用 TRTChain 共享 arena、Triton 人像后处理、CPU SGBM/DIS 几何及其自适应并行、GPU 融合和合成。逐帧墙钟包括等待预读 JPEG、上传、回传和同步，排除前 20 帧，不含 MV-HEVC 解码、视频编码或显示。未开启 `--profile` 时异步模块的墙钟不代表 GPU 耗时。同步剖析和质量检查分别单跑。

## 复现命令

本机可在 `Mask2Former/qnn/sbs_portrait/` 执行 `source ../../.sbs4090d/env.sh`，然后用 `frames="$W/frames"` 或 `frames="$W/vga"`。环境、模型、引擎及 SVD 数据只在本机保存。新机器请按项目说明准备依赖、权重和双目帧。

准备好 150 张按序号命名的 JPEG 后，把 `frames` 指向它们所在的目录。使用上述输入时，背景为仓库内的 `results/bg_sbs_0045.jpg`，每眼 960×540，初始化时放大。以下命令写入单独的目录，保留已提交的原始记录。

```bash
export OPENCV_FOR_THREADS_NUM=6 OMP_NUM_THREADS=4
frames=${frames:-$HOME/data/sbs/portrait_0121}
out=results/mr/repeat
for r in 1 2 3; do
    python prof/batch_mr_spike.py --frame "$frames/0001.jpg" --profiles 1080p --iters 100 --out "$out/run$r"
done
for r in 1 2 3; do
    python prof/batch_mr_spike.py --frame "$frames/0001.jpg" --profiles 1080p --iters 100 --b2-first --out "$out/reverse$r"
done
python prof/batch_mr_spike.py --frame "$frames/0001.jpg" --profiles small --iters 100 --out "$out/small"
python prof/batch_mr_spike.py --frame "$frames/0001.jpg" --profiles small --iters 100 --b2-first --out "$out/small_reverse"
for test in b1r1 b2r1 b2r2 b1r2 b1r3 b2r3 b1profile b2profile b1quality b2quality; do
    flags=()
    if [[ $test == b2* ]]; then flags+=(--batch-eyes); fi
    if [[ $test == *profile ]]; then flags+=(--profile); fi
    if [[ $test == *quality ]]; then flags+=(--dump); else flags+=(--key-frames ''); fi
    python run_pipeline.py --frames "$frames" --bg results/bg_sbs_0045.jpg --profiles 1080p \
        --person-kernel triton --skip 20 --no-preview --out "$out/$test" "${flags[@]}"
done
python eval_alpha.py --frames "$frames" --run "$out/b1quality"
python eval_alpha.py --frames "$frames" --run "$out/b2quality" --ref "$out/b1quality"
```

`run*/batch_spike.json` 先测 B1，`reverse*/batch_spike.json` 先测 B2。每轮独立启动进程，复用同一组引擎。`pipeline/b?r?.json` 是各次整帧运行的 stats.json，`pipeline/b?profile.json` 单独同步剖析，`pipeline/b?.eval.json` 用于对照成像质量。分割链的 act_mem_mb 是各引擎的工作区需求，不能直接相加作为显存峰值。流水线的 trt_mem_mb.arena 为共享缓冲区，gpu_mem_peak_mb_nvml 为运行期进程采样峰值（MiB）。

## 小尺寸对照

`small/` 与 `small_reverse/` 分别为 B1 优先与 B2 优先的分割链数据，使用独立的 small 动态 profile。480×640 时两种顺序下 B2 分别减少 18.3% 和 17.9% 的模型耗时。544×960 时仅减少 2.5% 和 1.7%。

`vga/` 的整帧对照使用同一段 150 帧。把上述 1080p JPEG 左右眼分别用 OpenCV INTER_AREA 非等比缩放到 640×480，再拼回 1280×480 并以质量 95 写 JPEG。复用整帧命令的前六次计时，将帧目录切换到缩小后的序列，替换为 `--profiles small --size-policy native`。这些帧用于性能对照，不用于评估原生 VGA 相机画质。三轮整帧 p50 的中位数为逐眼 33.06 ms、合批 32.74 ms，CPU 并行几何约 28 ms，NVML 峰值分别为 1230 和 1622 MiB。整帧只差约 1%，不能把纯模型的降幅套用到此路径。
