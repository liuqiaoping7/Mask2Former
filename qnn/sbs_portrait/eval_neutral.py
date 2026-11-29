"""Temporal / left-right consistency of dumped alphas, judged by an independent estimator.

eval_alpha.py measures with OpenCV's SGBM disparity and DIS flow, i.e. with the very estimates the
CPU geometry path uses, so it favours that path. Here both come from RAFT (torchvision), which
neither path uses.

  python eval_neutral.py --frames DIR --run NAME=DUMP_RUN [--run NAME=DUMP_RUN ...]

DUMP_RUN: a run_pipeline.py --dump output (C++ runs after cpp/tools/to_npz.py). Prints one line per run.
"""
import argparse
import json
import os
from glob import glob

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

import temporal_stereo as ts
from pipeline import work_size


class Raft:
    def __init__(self):
        self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).cuda().eval()

    @torch.inference_mode()
    def __call__(self, a, b):
        """a(x) ~ b(x + flow(x)) for two BGR work images; returns (h, w, 2)."""
        def prep(x):
            t = torch.from_numpy(x[:, :, ::-1].copy()).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
            return torch.nn.functional.pad(t, (0, -t.shape[-1] % 8, 0, -t.shape[-2] % 8), mode="replicate")
        flow = self.model(prep(a), prep(b), num_flow_updates=20)[-1][0, :, :a.shape[0], :a.shape[1]]
        return flow.permute(1, 2, 0).cpu().numpy()


def consistent(f, back, tol=1.5):
    """Forward-backward check: the way there and back cancels."""
    err = f + ts.warp_flow(back, f)
    return np.sqrt((err ** 2).sum(-1)) < tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--mono", action="store_true", help="single-view frames: temporal metrics only")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.run)
    n = min(len(glob(os.path.join(d, "dump", "*.npz"))) for d in runs.values())
    files = sorted(glob(os.path.join(args.frames, "*.jpg")))[:n]
    first = cv2.imread(files[0])
    eyes = 1 if args.mono else 2
    W = first.shape[1] // eyes
    ws, _ = work_size(W, first.shape[0])
    bw = max(1, int(round(10 * ws[1] / 540.0)))
    raft = Raft()
    res = {k: {m: [] for m in ("tiou", "tflk_band", "siou", "sflk_band")} for k in runs}
    prev_img, prev_alpha = None, {}
    for t, f in enumerate(files):
        frame = cv2.imread(f)
        img = [cv2.resize(frame[:, e * W:(e + 1) * W], ws, interpolation=cv2.INTER_AREA) for e in range(eyes)]
        if eyes == 2:
            lr, rl = raft(img[0], img[1]), raft(img[1], img[0])
            valid_s = consistent(lr, rl) & (np.abs(lr[..., 1]) <= 2)
            disp = -lr[..., 0]
        temporal = []
        if prev_img is not None:
            for e in range(eyes):
                back = raft(img[e], prev_img[e])
                temporal.append((back, consistent(back, raft(prev_img[e], img[e]))))
        for name, d in runs.items():
            z = np.load(os.path.join(d, "dump", f"{t:04d}.npz"))
            a = [z["a" + e].astype(np.float32) for e in "LR"[:eyes]]
            band = [ts.boundary_band(z["h" + e], bw) for e in "LR"[:eyes]]
            r = res[name]
            for e, (back, valid) in enumerate(temporal):
                warped = ts.warp_flow(prev_alpha[name][e], back)
                r["tiou"].append(ts.iou(a[e] > 0.5, warped > 0.5, valid))
                m = valid & band[e]
                if m.any():
                    r["tflk_band"].append(float(np.abs(a[e] - warped)[m].mean()))
            if eyes == 2:
                r2l = ts.warp_r2l(a[1], disp)
                r["siou"].append(ts.iou(a[0] > 0.5, r2l > 0.5, valid_s))
                m = valid_s & band[0]
                if m.any():
                    r["sflk_band"].append(float(np.abs(a[0] - r2l)[m].mean()))
            prev_alpha[name] = a
        prev_img = img
    out = {name: {m: float(np.mean(v)) for m, v in r.items() if v} for name, r in res.items()}
    for name, q in out.items():
        print(name, "  ".join(f"{m} {v:.5f}" for m, v in q.items()))
    if args.out:
        with open(args.out, "w") as fp:
            json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main()
