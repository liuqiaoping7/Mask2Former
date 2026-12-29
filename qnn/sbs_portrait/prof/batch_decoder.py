"""Time the three TensorRT arena schedules and check the mixed one against explicit concatenation."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from batch_diag import BASE, inputs, runners
from trt_common import TRTChain

LINKS = [None, {k: k for k in ("res2", "res3", "res4", "res5")},
         {"ms0": "ms0", "ms1": "ms1", "ms2": "ms2", "mf": "mask_features"}]


def check(mixed, x):
    """Keep independent copies because every standalone runner reuses its outputs."""
    bb, pd, td = mixed.runners
    features = []
    for eye in x.split(1):
        mf, ms = pd(bb(eye))
        features.append([t.clone() for t in (mf, *ms)])
    mf, *ms = [torch.cat(pair) for pair in zip(*features)]
    reference = td(ms, mf)
    actual = mixed(x)
    for k, value in reference.items():
        torch.testing.assert_close(actual[k], value, rtol=0, atol=0)


def measure(calls, iters, seed):
    rng = random.Random(seed)
    order = list(calls)
    times = {k: [] for k in calls}
    for i in range(8 + iters):
        rng.shuffle(order)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(calls) + 1)]
        events[0].record()
        for k, event in zip(order, events[1:]):
            calls[k]()
            event.record()
        events[-1].synchronize()
        if i >= 8:
            for k, a, b in zip(order, events, events[1:]):
                times[k].append(a.elapsed_time(b))
    return {k: dict(zip(("p50", "p95"), map(float, np.percentile(v, (50, 95))))) for k, v in times.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", type=Path, default=BASE.parents[1] / "weights")
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--profile", choices=("1080p", "small"), default="1080p")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--graphs", action="store_true", help="also time CUDA graph replay including input staging")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.iters <= 0:
        parser.error("--iters must be positive")
    torch.cuda.set_stream(torch.cuda.Stream())
    b1, b2 = [runners(args.plans, b, args.profile) for b in (1, 2)]
    hw = (768, 1344) if args.profile == "1080p" else (480, 640)
    x = inputs(args.frame, hw)
    left, right = x.split(1)
    calls, chains = {}, {}
    for graph in ([False, True] if args.graphs else [False]):
        suffix = "_graph" if graph else ""
        for name, engines in [("b1", b1), ("b2", b2), ("mixed", (b1[0], b1[1], b2[2]))]:
            key = name + suffix
            c = TRTChain(engines, LINKS, batch_decoder=name == "mixed", cuda_graph=graph)
            chains[key] = c
            if name == "mixed":
                check(c, x)
                if args.profile == "small":  # grow the arena, then revisit the original layout
                    check(c, inputs(args.frame, (544, 960)))
                check(c, x.flip(0))
                check(c, x)
            if graph:
                for data in ([left, right] if name == "b1" else [x, x.flip(0)]):
                    expected = chains[name](data)
                    for k, value in c(data).items():
                        torch.testing.assert_close(value, expected[k], rtol=0, atol=0)
            if name == "b1":
                calls[key] = lambda c=c: (c(left), c(right))
            else:
                calls[key] = lambda c=c: c(x)
    times = measure(calls, args.iters, args.seed)
    result = {"hw": hw, "iters": args.iters, "seed": args.seed, "pair_ms": times,
              "arena_mib": {k: c.layouts[tuple((left if k.startswith("b1") else x).shape)]["total"] / 2**20
                            for k, c in chains.items()}}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
