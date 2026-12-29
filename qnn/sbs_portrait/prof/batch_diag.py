"""Inspect original TensorRT kernel launches vs DETAILED rebuilds on the same two eyes."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from trt_backbone import TRTBackbone
from trt_pixel_decoder import TRTPixelDecoder
from trt_decoder import TRTDecoder


def inputs(path, hw):
    im = cv2.imread(str(path))
    assert im is not None and im.shape[1] % 2 == 0
    a = np.stack([cv2.resize(x, hw[::-1], interpolation=cv2.INTER_AREA) for x in np.hsplit(im, 2)])
    rgb = torch.from_numpy(a[..., ::-1].copy()).cuda().float()
    rgb = (rgb - rgb.new_tensor([123.675, 116.28, 103.53])) / rgb.new_tensor([58.395, 57.12, 57.375])
    return rgb.permute(0, 3, 1, 2).contiguous()


def runners(folder, batch, profile):
    def plan(name):
        files = [p for p in folder.glob(f"{name}_fp16_{profile}_*.plan")
                 if ("_b2" in p.stem) == (batch == 2) and "msdaup" not in p.stem
                 and (name == "decoder" or p.stem.endswith("_f16f"))]
        if len(files) != 1:
            raise ValueError(files)
        return str(files[0])
    return (TRTBackbone(plan("swinl_backbone")), TRTPixelDecoder(plan("pixel_decoder")),
            TRTDecoder(plan("decoder")))


def calls(models, x):
    bb, pd, td = models
    def backbone():
        return bb(x)
    feats = backbone()
    def pixel():
        return pd(feats)
    mf, ms = pixel()
    def decoder():
        return td(ms, mf)
    return backbone, pixel, decoder


def trace(fn, n, out):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    path = str(out.with_suffix(".trace.json"))
    prof.export_chrome_trace(path)
    ks = sorted((e for e in json.loads(Path(path).read_text())["traceEvents"] if e.get("cat") == "kernel"),
                key=lambda e: e["args"]["correlation"])
    def signature(e):
        return [e["name"], e["args"]["grid"], e["args"]["block"]]
    assert ks and len(ks) % n == 0, (out, len(ks))
    count = len(ks) // n
    result = []
    for i in range(count):
        group = ks[i::count]
        assert all(signature(e) == signature(group[0]) for e in group), (out, i)
        result.append(dict(zip(("name", "grid", "block"), signature(group[0])),
                           us=float(np.median([e["dur"] for e in group]))))
    out.write_text(json.dumps(result, indent=1))
    print(out.name, count, round(sum(k["us"] for k in result)), flush=True)


def pressure(models, x, n):
    """Perturb the cache immediately before a stage, keeping total traffic fixed."""
    import random

    buf = torch.ones(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    order = [0, 8, 64, 128, 256]
    rng = random.Random(5)
    results = {}
    for batch, engines in enumerate(models, 1):
        bb, pd, td = engines
        image = x[:batch]
        for key in ["pd", "td"]:
            samples = {str(size): [] for size in order}
            for i in range(n + 5):
                rng.shuffle(order)
                for size in order:
                    cut = size * 1024 * 1024
                    if cut < buf.numel():
                        buf[cut:].add_(1)
                    data = bb(image)
                    if key == "td":
                        mf, ms = pd(data)
                    if cut:
                        buf[:cut].add_(1)
                    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start.record()
                    if key == "pd":
                        pd(data)
                    else:
                        td(ms, mf)
                    end.record()
                    end.synchronize()
                    if i >= 5:
                        samples[str(size)].append(start.elapsed_time(end))
            results[key + str(batch)] = samples
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=Path, default=BASE.parents[1] / "weights")
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", choices=["1080p", "small"], default="1080p")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--pressure", action="store_true", help="perturb inter-stage cache residency")
    mode.add_argument("--ncu", type=int, choices=[1, 2], help="one warmed NVTX range for Nsight Compute")
    mode.add_argument("--rebuild", action="store_true", help="build DETAILED engines under OUT/weights")
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.iters <= 0:
        ap.error("--iters must be positive")
    if args.rebuild:
        import shutil
        from unittest.mock import patch
        import seg
        import trt_common as tc
        from batch_mr_spike import load

        plans = args.out / "weights"
        plans.mkdir(exist_ok=False)
        shutil.copy(args.plans / "trt_timing.cache", plans)
        original = tc.build

        def detailed(*a, **kw):
            kw["detailed"] = True
            return original(*a, **kw)

        with patch.object(seg, "REPO", str(args.out.resolve())), patch.object(tc, "build", detailed):
            for batch in (1, 2):
                load(args.profile, batch)
        return
    torch.cuda.set_stream(torch.cuda.Stream())
    hw = (768, 1344) if args.profile == "1080p" else (480, 640)
    x = inputs(args.frame, hw)
    if args.ncu:
        bb, pd, td = runners(args.plans, args.ncu, args.profile)

        def run():
            for eye in x.split(args.ncu):
                mf, ms = pd(bb(eye))
                td(ms, mf)
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("sbs"):
            run()
            torch.cuda.synchronize()
        return
    groups = []
    for batch in (1, 2):
        engines = runners(args.plans, batch, args.profile)
        groups.append(engines)
        if args.pressure:
            continue
        for key, runner, fn in zip(("bb", "pd", "td"), engines, calls(engines, x[:batch])):
            out = args.out / f"{key}{batch}.json"
            inspector = runner.engine.create_engine_inspector()
            out.with_suffix(".layers.json").write_text(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
            trace(fn, args.iters, out)

    if args.pressure:
        samples = pressure(groups, x, args.iters)
        (args.out / "pressure.json").write_text(json.dumps(samples, indent=1))
        return

    def pair():
        for engines, images in zip(groups, ((x[:1], x[1:]), (x,))):
            bb, pd, td = engines
            for eye in images:
                mf, ms = pd(bb(eye))
                td(ms, mf)
    trace(pair, args.iters, args.out / "pair.json")


if __name__ == "__main__":
    main()
