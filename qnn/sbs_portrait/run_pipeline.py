"""Run the production pipeline on an SBS frame sequence and record latency / memory.

  python run_pipeline.py --frames DIR --bg BG.jpg --out OUT [--dump] [--profile]
                         [--mode opt|ref] [--size-policy official|aligned|native] [--profiles exact]

--profile : synchronize CUDA around GPU modules for a per-module breakdown
            (end-to-end numbers of a --profile run include those syncs).
--dump    : save per-frame alphas / probs / masks (OUT/dump/*.npz) for eval_alpha.py.
Writes OUT/stats.json, OUT/key_XXXX.png (full-res SBS) and OUT/preview.mp4 (half-res).
Any eye size (VGA .. 1080p); several sizes in one process: run_multires.py.
--render gl|vulkan: present the result in a window through CUDA interop instead of downloading it
(the pipeline becomes a producer thread, see render/); no preview.mp4 and key_XXXX.png then.
"""
import argparse
import json
import os
import resource
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import cv2
import numpy as np
import psutil
import torch

from pipeline import SBSPortraitPipeline, Timer


class MemMonitor(threading.Thread):
    """Samples this process's GPU memory (NVML) and RSS every `period` seconds."""

    def __init__(self, period=0.01):
        super().__init__(daemon=True)
        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pid, self.proc = os.getpid(), psutil.Process()
        self.period, self.stop_ = period, threading.Event()
        self.gpu_peak = self.rss_peak = 0

    def gpu_used(self):
        for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h):
            if p.pid == self.pid:
                return p.usedGpuMemory or 0
        return 0

    def run(self):
        while not self.stop_.is_set():
            self.gpu_peak = max(self.gpu_peak, self.gpu_used())
            self.rss_peak = max(self.rss_peak, self.proc.memory_info().rss)
            time.sleep(self.period)

    def reset(self):
        self.gpu_peak = self.gpu_used()
        self.rss_peak = self.proc.memory_info().rss

    def stop(self):
        self.stop_.set()
        self.join()


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).strip()
    except Exception:
        return "?"


def trt_mem(seg):
    """TensorRT runtime buffers (MB): chain arena, shared scratch pool, standalone output buffers."""
    import trt_common as tc

    mb = lambda t: (t.numel() * t.element_size() / 2**20) if t is not None else 0.0  # noqa: E731
    runners = [r for r in (getattr(seg, "trt", None), getattr(seg, "trt_pd", None), getattr(seg, "trt_td", None)) if r]
    return {"arena": mb(seg.chain.arena) if getattr(seg, "chain", None) else 0.0, "pool": mb(tc.POOL.buf),
            "out_bufs": sum(mb(t) for r in runners if r.buf for t in r.buf.values())}


def run_sequence(pipe, files, out, timer, mon=None, dump=False, keys=(), skip=5, preview=True):
    """Process `files` with `pipe` (decode prefetched, encode asynchronous, like a player) and
    return the stats dict; latency excludes the first `skip` frames."""
    os.makedirs(out, exist_ok=True)
    if dump:
        os.makedirs(os.path.join(out, "dump"), exist_ok=True)
    timer.clear()
    torch.cuda.reset_peak_memory_stats()
    if mon is not None:
        mon.reset()
    W, H = pipe.W, pipe.H
    writer = cv2.VideoWriter(os.path.join(out, "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H // 2)) if preview else None
    # I/O off the critical path: decode of the next frame is prefetched, encoding is asynchronous
    io = ThreadPoolExecutor(1, thread_name_prefix="decode")
    enc = ThreadPoolExecutor(1, thread_name_prefix="encode")
    nxt = io.submit(cv2.imread, files[0])
    pending = None
    frame_ms = []
    for t, f in enumerate(files):
        if t:
            timer.new_frame()
        torch.cuda.nvtx.range_push(f"frame{t}")  # per-frame range for nsys (prof/nsys_analyze.py)
        t0 = time.perf_counter()
        with timer("read"):  # wait for the prefetched frame
            frame = nxt.result()
            if t + 1 < len(files):
                nxt = io.submit(cv2.imread, files[t + 1])
        r = pipe.process(frame)
        if pipe.sink is not None and pipe.sink.closed:  # window closed
            break
        with timer("encode"):  # bounded queue: at most one encode in flight
            if writer is not None:
                if pending is not None:
                    pending.result()
                o = r["out"].copy()  # r["out"] is a reused pinned buffer
                pending = enc.submit(lambda o: writer.write(cv2.resize(o, (W, H // 2), interpolation=cv2.INTER_AREA)), o)
        if pipe.sink is None:  # with a sink: process() synchronised its stream
            torch.cuda.synchronize()
        frame_ms.append((time.perf_counter() - t0) * 1000.0)
        if t == 0:
            first_frame_unix = time.time()
        torch.cuda.nvtx.range_pop()
        # outputs for correctness checks (not timed)
        if dump:
            r = {k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in r.items()}
            np.savez_compressed(os.path.join(out, "dump", f"{t:04d}.npz"),
                                aL=r["aL"].astype(np.float16), aR=r["aR"].astype(np.float16),
                                pL=(r["pL"] * 255 + 0.5).astype(np.uint8), pR=(r["pR"] * 255 + 0.5).astype(np.uint8),
                                hL=r["hL"], hR=r["hR"])
        if t in keys and r["out"] is not None:
            cv2.imwrite(os.path.join(out, f"key_{t:04d}.png"), r["out"])
    if pending is not None:
        pending.result()
    if writer is not None:
        writer.release()
    io.shutdown()
    enc.shutdown()
    fm = np.array(frame_ms[skip:])
    mods = timer.summary(skip=skip)
    stats = {
        "commit": git_rev(), "frames": len(files), "profile_sync": timer.sync, "first_frame_unix": first_frame_unix,
        "eye_wh": [W, H], "work_wh": list(pipe.ws), "work_params": pipe.params,
        "geo_threads": pipe.geo_threads, "geo_parallel": bool(getattr(pipe, "geo_par", False)),
        "e2e_ms": {"median": float(np.median(fm)), "mean": float(fm.mean()), "p95": float(np.percentile(fm, 95)),
                   "std": float(fm.std()), "first": float(frame_ms[0])},
        "fps": float(1000.0 / np.median(fm)),
        "modules_ms": dict(sorted(mods.items(), key=lambda x: -x[1])),
        "torch_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "gpu": torch.cuda.get_device_name(0),
    }
    stats["trt_mem_mb"] = trt_mem(pipe.seg)
    if mon is not None:
        stats["gpu_mem_peak_mb_nvml"] = mon.gpu_peak / 2**20
        stats["rss_peak_mb"] = mon.rss_peak / 2**20
    return stats


def pip_source(arg):
    """--pip value -> SBSPortraitPipeline pip argument."""
    if not arg:
        return None
    if arg == "frame":
        return "frame"
    if arg == "icon":
        from pip_compose import make_icon
        return make_icon(512)
    return cv2.imread(arg, cv2.IMREAD_UNCHANGED)


def run_rendered(args, files, make_pipe, timer, mon, keys):
    """Producer thread: pipeline construction and the frame loop; this (main) thread: the window."""
    from render.ring import Presenter, run_decoupled

    h, w = cv2.imread(files[0]).shape[:2]
    window = tuple(map(int, args.window.split("x"))) if args.window else None
    pres = Presenter(args.render, w, h, slots=args.slots, zerocopy=args.present == "zerocopy", vsync=bool(args.vsync),
                     drop=args.queue == "drop", window=window, check=args.render_check, validate=args.validate)
    print(pres.description, flush=True)
    os.makedirs(args.out, exist_ok=True)

    def save_key(t, rgba):  # key frames as the graphics API drew them
        if t in keys:
            cv2.imwrite(os.path.join(args.out, f"render_{t:04d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))

    pres.on_checked = save_key

    def produce():
        t0 = time.perf_counter()
        pipe = make_pipe()
        pipe.sink = pres
        init_s = time.perf_counter() - t0
        stats = run_sequence(pipe, files, args.out, timer, mon, args.dump, keys, args.skip, preview=False)
        pipe.close()
        return init_s, stats

    init_s, stats = run_decoupled(pres, produce)
    stats["render"] = pres.stats()
    pres.close()
    return init_s, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--bg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--key-frames", default="0,75,149")
    ap.add_argument("--skip", type=int, default=5, help="warm-up frames excluded from latency stats")
    ap.add_argument("--mode", default="opt", choices=("opt", "ref"))
    ap.add_argument("--size-policy", default="official", choices=("official", "native", "aligned"))
    ap.add_argument("--pip", default="", help="picture-in-picture: frame | icon | <SBS RGBA png>")
    ap.add_argument("--compose-kernel", default="triton", help="pip_compose.KINDS")
    ap.add_argument("--msda-plugin", default="builtin", choices=("builtin", "upstream"))
    ap.add_argument("--trt-arena", type=int, default=1, help="1: TRTChain arena, 0: per-engine buffers + pool")
    ap.add_argument("--fp16-features", type=int, default=1, help="FP16 backbone -> pixel decoder tensors")
    ap.add_argument("--profiles", default="exact", help="trt_common.PROFILE_SETS name")
    ap.add_argument("--geo-threads", type=int, default=4, choices=(1, 4, 6),
                    help="1 serial, 4 adaptive, 6 parallel SGBM and four independent DIS directions")
    ap.add_argument("--gpu-lr-check", action="store_true", help="check left/right disparity consistency on GPU")
    ap.add_argument("--trt-graph", action="store_true", help="CUDA graph replay for a fixed-size TensorRT arena")
    batch = ap.add_mutually_exclusive_group()
    batch.add_argument("--batch-eyes", action="store_true", help="one batch-2 TensorRT call for both eyes")
    batch.add_argument("--batch-decoder", action="store_true", help="batch only the final transformer decoder")
    ap.add_argument("--person-kernel", default="cuda", choices=("cuda", "triton"))
    ap.add_argument("--post-kernels", default="triton", choices=("triton", "torch"))
    ap.add_argument("--no-preview", action="store_true", help="no preview.mp4 (comparison with cpp/)")
    ap.add_argument("--render", default="", choices=("", "gl", "vulkan"), help="present in a window (render/)")
    ap.add_argument("--present", default="zerocopy", choices=("zerocopy", "copy"), help="copy: through host memory")
    ap.add_argument("--queue", default="block", choices=("block", "drop"), help="full queue: wait or drop the oldest")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--vsync", type=int, default=1)
    ap.add_argument("--window", default="", help="window size WxH")
    ap.add_argument("--render-check", type=int, default=0, help="first N frames: read the drawn image back and compare")
    ap.add_argument("--validate", action="store_true", help="Vulkan validation layer (VK_LAYER_PATH)")
    args = ap.parse_args()
    files = sorted(glob(os.path.join(args.frames, "*.jpg")))[: args.max_frames]
    keys = {int(k) for k in args.key_frames.split(",") if k}

    mon = MemMonitor()
    mon.start()
    timer = Timer(sync=args.profile)

    def make_pipe():
        return SBSPortraitPipeline(cv2.imread(files[0]), cv2.imread(args.bg), timer=timer, mode=args.mode,
                                   size_policy=args.size_policy, profiles=args.profiles, pip=pip_source(args.pip),
                                   compose_kernel=args.compose_kernel, msda_plugin=args.msda_plugin,
                                   trt_arena=bool(args.trt_arena), fp16_features=bool(args.fp16_features),
                                   person_kernel=args.person_kernel, post_kernels=args.post_kernels,
                                   batch_eyes=args.batch_eyes, batch_decoder=args.batch_decoder,
                                   geo_threads=args.geo_threads, gpu_lr_check=args.gpu_lr_check, trt_graph=args.trt_graph)

    if args.render:
        assert args.mode == "opt", "--render needs the GPU compositor"
        init_s, stats = run_rendered(args, files, make_pipe, timer, mon, keys)
    else:
        t_init = time.perf_counter()
        pipe = make_pipe()
        init_s = time.perf_counter() - t_init
        stats = run_sequence(pipe, files, args.out, timer, mon, args.dump, keys, args.skip, not args.no_preview)
    mon.stop()
    stats.update({"init_s": init_s, "mode": args.mode, "size_policy": args.size_policy, "profiles": args.profiles,
                  "opencv_threads": cv2.getNumThreads(), "batch_eyes": args.batch_eyes,
                  "batch_decoder": args.batch_decoder, "skip": args.skip, "preview": not (args.no_preview or args.render),
                  "gpu_lr_check": args.gpu_lr_check, "trt_graph": args.trt_graph,
                  "person_kernel": args.person_kernel, "post_kernels": args.post_kernels,
                  "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    with open(os.path.join(args.out, "stats.json"), "w") as fp:
        json.dump(stats, fp, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
