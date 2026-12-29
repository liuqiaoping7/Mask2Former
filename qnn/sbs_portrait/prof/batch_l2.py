"""Measure TensorRT activation-cache sensitivity. No hardware counter access is required."""
import argparse
import ctypes as ct
import json
import random
from pathlib import Path

import torch

from batch_decoder import LINKS, measure
from batch_diag import BASE, inputs, runners
from trt_common import TRTChain


def driver(status):
    if status:
        raise RuntimeError(f"CUDA driver call failed with code {status}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", type=Path, default=BASE.parents[1] / "weights")
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    torch.cuda.set_stream(torch.cuda.Stream())
    x = inputs(args.frame, (768, 1344))
    cuda = ct.CDLL("libcuda.so.1")
    # CUDA Driver API, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE and
    # CU_LIMIT_PERSISTING_L2_CACHE_SIZE, both in bytes.
    max_bytes, old = ct.c_int(), ct.c_size_t()
    driver(cuda.cuDeviceGetAttribute(ct.byref(max_bytes), 108, torch.cuda.current_device()))
    driver(cuda.cuCtxGetLimit(ct.byref(old), 6))
    print("Device maximum / initial context limit (bytes)", max_bytes.value, old.value)
    rng = random.Random(args.seed)
    results = {}
    try:
        for batch in (1, 2):
            chain = TRTChain(runners(args.plans, batch, "1080p"), LINKS)
            images = x.split(batch)

            def run():
                for image in images:
                    chain(image)

            run()
            torch.cuda.synchronize()
            contexts = [row[0] for row in chain.ctxs]  # one fixed 1080p profile
            budgets = [mib for mib in (0, 1, 4, 8, 16) if (mib << 20) * len(contexts) <= max_bytes.value]
            if len(budgets) < 2:
                raise RuntimeError("device cannot reserve 1 MiB per stage")
            rng.shuffle(budgets)
            for mib in budgets:
                driver(cuda.cuCtxResetPersistingL2Cache())
                total = (mib << 20) * len(contexts)
                driver(cuda.cuCtxSetLimit(6, ct.c_size_t(total)))
                for ctx in contexts:
                    ctx.persistent_cache_limit = mib << 20
                    if ctx.persistent_cache_limit != mib << 20:
                        raise RuntimeError("TensorRT did not accept the requested limit")
                result = measure({"pair": run}, args.iters, args.seed)["pair"]
                actual = ct.c_size_t()
                driver(cuda.cuCtxGetLimit(ct.byref(actual), 6))
                result["cuda_limit_bytes"] = actual.value
                results[f"b{batch}_{mib}"] = result
                print(batch, mib, result, flush=True)
            for ctx in contexts:
                ctx.persistent_cache_limit = 0
    finally:
        torch.cuda.synchronize()
        driver(cuda.cuCtxResetPersistingL2Cache())
        driver(cuda.cuCtxSetLimit(6, old))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"max_bytes": max_bytes.value, "initial_bytes": old.value,
                                    "seed": args.seed, "iters": args.iters, "pair_ms": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
