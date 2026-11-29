# sbs_portrait 的 C++ / CUDA 版（学习用）

默认生产流水线（`pipeline.py` 的 `mode="opt"`、`official` 尺寸策略、`exact` profiles）的 C++ 实现，不依赖 torch。几何部分默认在 GPU 上做（见下），另支持单目输入（`--mono`）。engine 仍由 Python 构建，这里只加载 `.plan`。支持画中画（`frame` / `icon`），不支持 `aligned` / `native`、`ref` 模式和 `--interleave`。

## 构建与运行

```
./build_deps.sh                                   # cmake、OpenCV 5.1.0、本工程（装在 ~/data/sbs/cpp）
python tools/export_assets.py --out ~/data/sbs/cpp/assets   # 模型常量、plan 路径、测试图标
~/data/sbs/cpp/build/sbs_portrait --assets ~/data/sbs/cpp/assets/assets.txt \
    --frames DIR --bg BG.jpg --out OUT [--kernel cuda|tex_point|tex_linear] [--pip frame|icon|png]
    [--sets DIR --sizes WxH,...] [--profile] [--op-times] [--dump] [--max-frames 150]
    [--geometry gpu|cpu] [--mono]
```

## 代码对照（建议按此顺序读）

| 文件 | 内容 | 对应 Python |
|---|---|---|
| `src/gpu.hpp` | device / pinned buffer、stream、event 的 RAII | torch 分配器与 Stream、`gpu_post.Pinned` |
| `kernels/post.cu` | warp、box（三种访存方式）；validity、膨胀、腐蚀、分位数、guided、EMA、fusion | `gpu_post.py`、`warp_box.py` |
| `kernels/resize.cu` | INTER_AREA 缩放 + 归一化 | `area_cuda.py`（生产用 `area_triton.py`） |
| `kernels/person.cu` | query 权重、person 融合 kernel、panoptic 规则 | `seg._person_fused`、`person_cuda.py` |
| `kernels/compose.cu` | 合成 + 画中画 | `pip_compose.py` |
| `src/trt_chain.cpp` | TensorRT C++ API：profile 选择、单 arena 三段链 | `trt_common.TRTChain` |
| `src/segmenter.cpp` | tap 权重、分割 | `seg.py` |
| `src/geometry.hpp` | SGBM、DIS、视差范围、线程池 | `temporal_stereo.py` |
| `src/gpu_geometry.cpp`、`kernels/geometry.cu` | 几何的 GPU 版 | 无 |
| `kernels/color.cu`、`src/capi.cpp` | NV12 ↔ BGR、C 接口 | 无 |
| `src/pipeline.cpp` | 背景估计、逐帧编排、三条 stream、几何自适应并行 | `pipeline.py` |
| `src/main.cpp` | 解码预取、统计、dump | `run_pipeline.py`、`run_multires.py` |

## 几何计算：`--geometry gpu|cpu`

| | `gpu`（默认） | `cpu`（参考实现） |
|---|---|---|
| 缩小转灰度 | CUDA kernel | OpenCV |
| 时序光流（前向、后向） | 硬件光流单元（NVOFA），逐像素 | DIS |
| 左右视差 | NVOFA 左右互算取水平分量，2x2 网格 + 左右一致性检查 + 3x3 中值 | SGBM + 左右一致性检查 |
| 实现 | `src/gpu_geometry.cpp`、`kernels/geometry.cu` | `src/geometry.hpp` |

`gpu` 需要带 NVOFA 的 GPU（RTX 30 系及以后）、驱动自带的 `libnvidia-opticalflow.so.1`，构建需光流 SDK 头文件（`build_deps.sh` 拉到 `~/data/sbs/cpp/nvof`）；初始化失败时回退到 `cpu` 并打印原因。背景深度放置和视差范围只在启动时算一次，仍用 CPU。

实测（RTX 4060，双目 3840x1080 / 单目 1920x1080）：几何阶段由 CPU 约 95 / 30 ms 变为 GPU 约 12 / 5 ms，与分割推理并行，帧率不变；进程 CPU 由约 430% / 330% 降到约 110%（发布端全链路为 31% / 24%）。

两者输出接近但不相同。验收（4 段 SVD 人像，90～150 帧）：

- 对 `cpu` 路径：alpha MAE ≤ 0.0016、IoU 均值 ≥ 0.9947（容差 0.01 / 0.99）。
- `eval_alpha.py` 用 CPU 版的 SGBM / DIS 度量时序与左右闪烁，对 `cpu` 路径天然自洽（`sflk_band` 会显示 +450% 左右，互换裁判则结果对调），不能用于比较两种几何。
- 改用 `../eval_neutral.py`（RAFT 光流做裁判）：tIoU / sIoU 差 ≤ 0.1%；时序边界闪烁 -3.7%～+4.0%；左右边界差 -20%～+7.7%（仅 0119 超出 ±5%）；单目持平或略好。

## C 接口

`src/capi.h`（`libsbs_vbg.so`）供其他进程内调用：内存 BGR，或显存 NV12（NVDEC 输出进、NVENC 输入出）。

## `--kernel`：访存方式

| 算子 | `cuda` | `tex_point` | `tex_linear` |
|---|---|---|---|
| 缩放 | global | 1-D 纹理读源字节 | BGRA 副本 + 硬件双线性，合并相邻 tap |
| person | global + shared 计数 | 1-D 半精度纹理 | 每帧拷到 layered array + 硬件双线性 |
| warp / box | global | 1-D 纹理 | pitch2D 硬件双线性 |
| 合成 / 画中画 | global | alpha 与源图走 1-D 纹理 | 硬件双线性（alpha 需 pitched 副本） |

逐点算子和归约（soft、EMA、fill、分位数、validity 等）只有一种实现：每个输入按线程自己的下标读一次，纹理通路没有可利用的东西。

硬件滤波权重是 8-bit 定点，`tex_linear` 的结果与 OpenCV / torch 不同（误差见 `../results/mr/cpp/LOG.md`）。

## 校验与测量

```
python tools/dump_ref.py --frames DIR --bg BG.jpg --out REF --n 6      # Python 的逐阶段张量
sbs_portrait ... --stage-dir CPP --stage-frames 6                      # C++ 的同名张量
python tools/compare.py REF CPP
./bench.sh [latency] [profile] [multires] [quality]                    # 与 Python 版对比
```

`--stage-dir` 的运行耗时不可用（在计时区间内下载张量）。

## 结果上屏

`--render gl|vulkan`（CUDA → OpenGL / Vulkan 零拷贝）及 `render_bench`：实现在 `render/`，接口在 `src/sink.hpp`，用法见 `../render/README.md`。
先跑 `../render/setup_deps.sh`；缺这些依赖时构建会自动跳过渲染部分。
