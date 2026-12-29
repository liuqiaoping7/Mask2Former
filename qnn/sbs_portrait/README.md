# SBS 双目人像分割 + SBS 虚拟背景 benchmark

双目 SBS（左 | 右，每眼 VGA～1080p 任意分辨率）视频逐眼做人像分割，与 SBS 立体虚拟背景逐眼融合，并评估连续帧下 mask 的时域稳定性与左右眼一致性。完整分析与结论见 QNN 仓库 `docs/Mask2Former-session.md`。

**[RTX 4090 D 双目实测](results/mr/4090d/README.md)**。每眼 1080p，全程合批未带来稳定收益。固定分辨率的 Python 流水线可在 `run_pipeline.py` 加 `--geo-threads 6 --gpu-lr-check --trt-graph`，本机逐眼整帧 p50 从 48.55 降至 38.77 ms。仅比较模型时，`--batch-decoder --trt-graph` 为 29.52 ms/双眼。详见 [优化对照与复现](results/mr/4090d/optimization.md)。这些选项默认关闭，不影响 C++ 流水线。

## 依赖

- detectron2、本仓库 Mask2Former（需编译 `mask2former/modeling/pixel_decoder/ops`）、opencv-python。
- FFmpeg ≥ 7.1（解码 iPhone 空间视频 MV-HEVC），用 `"$FFMPEG" -version` 检查实际版本，部分 imageio-ffmpeg wheel 只带 7.0.2。
- 权重放到仓库根目录 `weights/`（默认 Swin-L COCO panoptic）：
  ```bash
  mkdir -p weights && cd weights
  curl -LO https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_large_IN21k_384_bs16_100ep/model_final_f07440.pkl
  ```

## 数据

[SVD: Spatial Video Dataset](https://cd-athena.github.io/SVD/)（CC BY-NC 4.0）iPhone 16 Pro 空间视频，每眼 1920×1080@30，基线 19.27 mm。人像 `0121`，背景 `0045`。

```bash
export FFMPEG=/path/to/ffmpeg
./prepare_svd.sh download ~/data/svd 0121 0045
./prepare_svd.sh frames ~/data/svd 0121 ~/data/sbs/portrait_0121 150
./prepare_svd.sh frames ~/data/svd 0045 ~/data/sbs/bg_0045 1
# 可选：对全部 150 段片段打分，挑选人像/背景片段
./prepare_svd.sh download ~/data/svd $(seq -f "%04g" 1 150)
./prepare_svd.sh thumbs ~/data/svd ~/data/svd_thumbs
python select_clips.py --thumbs ~/data/svd_thumbs --out ~/data/sbs/select
```

## 运行

```bash
python sbs_portrait_bench.py --frames ~/data/sbs/portrait_0121 --bg ~/data/sbs/bg_0045/0001.jpg \
    --cache ~/data/sbs/cache_swinl --out ~/data/sbs/run
```

- 输出：`metrics.md/json`（各配置指标与延迟）、`composite_*.mp4`、关键帧 SBS 合成图与 alpha、边界抖动热力图。
- `--cache` 缓存逐帧分割结果（含分割耗时），调后处理时不必重复推理。
- 默认逐眼推理（Swin-L 在 8 GB 显存上无法双眼 batch）；显存足够时加 `--batch-eyes`。
- 各配置含义见 `sbs_portrait_bench.py` 文件头；早期 `results/` 记录使用 RTX 4060，4090 D 补测单列在 `results/mr/4090d/`。

## 生产流水线与优化测量

`sbs_portrait_bench.py` 每帧要算 6 个对比配置和全部一致性指标，用于算法对比；部署只走 final 一条路径：

- `pipeline.py`：生产流水线（分割 → 视差/光流 → soft → 引导滤波 → 时域 EMA → 立体融合 → 全分辨率合成 + 可选画中画），逐模块计时。
- `run_pipeline.py`：端到端延迟、逐模块耗时（`--profile` 时 GPU 模块前后同步）、NVML 显存峰值、RSS 峰值；`--dump` 保存逐帧 alpha 供离线评估。
- `eval_alpha.py`：离线计算 3D 质量指标，并与参考运行（基线）对比 alpha 误差和关键帧 PSNR。
- `opt_step.sh <name>`：一次优化的标准测量流程，结果写入 `results/opt/<name>/`。

固定尺寸的 1080p 双目视频可参考如下命令。六路几何适合 CPU 核数充足、GPU 分割快于 CPU 几何的机器。默认逐眼处理，`--batch-eyes` 将三个阶段全部合批，`--batch-decoder` 仅合批末级，两者互斥。首次使用会按需构建对应批量的引擎。CUDA Graph 和仅末级合批需要默认启用的共享 arena。

```bash
OPENCV_FOR_THREADS_NUM=6 OMP_NUM_THREADS=4 python run_pipeline.py \
    --frames ~/data/sbs/portrait_0121 --bg results/bg_sbs_0045.jpg --out ~/data/sbs/fast \
    --profiles 1080p --person-kernel triton --skip 20 --no-preview \
    --geo-threads 6 --gpu-lr-check --trt-graph
```

### 优化后的流水线（默认开启）

| 模块 | 实现 | 开关 |
| ---- | ---- | ---- |
| 模型输入缩放 | GPU：OpenCV INTER_AREA 权重 + 归一化融合的 Triton kernel（`area_triton.py`；CUDA global / 纹理采样对照实现见 `area_cuda.py`），直接读已上传的整帧 | `pre=[seg.preprocess_gpu(eye)]` |
| backbone | TensorRT FP16 动态形状 engine，形状无关的 Swin 导出（`dyn_export.py`、`trt_backbone.py`） | `backbone="trt"`、`profiles` |
| pixel decoder | TensorRT FP16 engine，MSDA 用内置 `MultiscaleDeformableAttnPlugin_TRT`，闭式位置编码，多尺度特征 NHWC 输出（`trt_pixel_decoder.py`） | `pixel_decoder="trt"` |
| transformer decoder | 推理专用 forward 导出的 TensorRT FP16 engine，注意力 mask 为有限值加性 mask（`trt_decoder.py`） | `fast_decoder`、`decoder="trt"` |
| TensorRT 运行时 | 多 optimization profile（常见离散尺寸用精确 profile + ranged 兜底），懒创建执行上下文；三段以线性链运行在一个乒乓 arena 里（只保留存活的 scratch 与段间张量，段间特征 FP16），1080p 显存峰值 1078 MB（`trt_common.py` 的 `TRTChain`） | `profiles="exact"`、`trt_arena`、`fp16_features` |
| person 后处理 | CUDA 融合 kernel（`person_cuda.py`，shared memory 计数），直接输出到工作网格；Triton 版（`person_triton.py`）可选 | `fused`、`person_kernel="cuda"` |
| alpha 后处理 + 合成 | GPU（`gpu_post.py`：精确等价的快速椭圆膨胀；warp 与可分离 box 为 Triton kernel，`warp_box.py`），pinned 缓冲上传 / 回传 | `post="gpu"`、`post_kernels="triton"` |
| 视差 / 光流 | CPU 工作线程，与 GPU 分割并行；结果在工作线程内经独立 copy stream 上传；几何晚于 GPU 时自动拆成 4 路并行 | `geo_threads`、`geo_late_ms` |
| 合成 + 画中画 | Triton 融合合成 kernel + 画中画 kernel（`pip_compose.py`，另有 torch / CUDA / CUDA 纹理采样实现） | `compose_kernel`、`pip` |

`person_cuda.py` 首次使用时用 nvcc 编译（需要 CUDA toolkit，默认 `CUDA_HOME=/usr/local/cuda-12.8`，缓存在 `~/.cache/torch_extensions`）；没有编译环境时用 `--person-kernel triton`。首次运行在 `weights/` 下构建三个 engine（`exact` 集合 14 个 profile：约 5.5～11 分钟，主机内存峰值约 10 GB，plan 共 653 MB），之后启动约 7 s。engine 与 GPU 型号、TensorRT 版本绑定，不入库。`pixel_decoder="torch"` 路径的 `compile_decoders` 仍可用，其 Inductor 缓存写在 `weights/inductor_cache`。逐项优化的测量结果见 `results/opt/`（`rejected_*` 为已回退的尝试），过程与候选池见 `results/opt/LOG.md`。

## 多分辨率（每眼 VGA～1080p）

- 尺寸策略 `size_policy`：`official`（默认，短边 800 / 长边 ≤ 1333，与 detectron2 测试尺寸一致）、`aligned`（边长对齐 Swin 第三阶段窗口，满足精度容差，非 16:9 尺寸快 5%～14%）、`native`（小图不放大，VGA 2.2 倍提速，边界质量下降）。
- 后处理在约 960x540 像素的工作网格上进行，像素尺寸的算子按工作网格高度缩放；1080p 时与原实现完全相同。
- `make_multires.py`：由 1080p 片段生成测试分辨率（6 种常见 + 4 种随机）；`run_multires.py`：一个进程依次 / 交替处理多种分辨率；`mr_bench.sh <name> <mode> <size_policy>`：测量 + 逐模块 + 每种分辨率离线评估，结果在 `results/mr/<name>/`；`prof/mr_tables.py` 生成汇总表。
- TensorRT plugin 对照：`trt_plugin/msda_upstream_plugin.cu` 是直接包装工程自带 MSDeformAttn CUDA kernel 的 IPluginV3 插件（`trt_msda_plugin.py` 编译 / 加载，需要 TensorRT 头文件，见文件头），`--msda-plugin upstream` 用它代替内置插件；精度对比见 `prof/msda_plugin_spike.py`、`results/mr/msda_plugin/`。
- 手写 kernel 对照（CUDA → 纹理 → Triton）：缩放 `area_cuda.py`、合成与画中画 `pip_compose.py`、person 融合 `person_cuda.py`、warp 与 box `warp_box.py`；测量脚本 `prof/{area,pip,ops}_spike.py`，结论见 QNN 仓库 `docs/Mask2Former-sbs-portrait-opt.md` 第十二节。
- C++ / CUDA 版（学习用，不依赖 torch，含纹理访存对照）：`cpp/`，见 `cpp/README.md`；与本流水线的对比在 `results/mr/cpp/LOG.md`。
- 结果上屏：`--render gl|vulkan`（CUDA 互操作零拷贝，生产者-消费者，Python 与 C++），见 `render/README.md`；测量在 `results/mr/render/LOG.md`。
- 画中画：`--pip frame`（本地 SBS 原图）或 `--pip icon` / `--pip <SBS RGBA png>`，每眼缩放到 H/8 × W/8 放在右上角，深度在人物之前。
- `prof/` 中第一、二轮的剖析脚本（`pd_spike.py`、`td_spike.py`、`batch_spike.py`、`merge_spike.py`、`seg_breakdown.py` 等）按当时的 1080p 静态 engine 接口编写，没有随多分辨率改造维护，复现请切到 `sbs-portrait-baseline` 分支。
- 试验与结论见 `results/mr/LOG.md`，完整分析见 QNN 仓库 `docs/Mask2Former-sbs-portrait-opt.md` 第十一节。
