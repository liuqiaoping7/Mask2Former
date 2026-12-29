"""Production SBS portrait pipeline: only the `final` alpha path of sbs_portrait_bench.py.

frame -> per-eye person segmentation -> disparity + optical flow -> soft alpha ->
guided filter -> temporal EMA -> stereo fusion -> full-res SBS composite.

Any eye size from VGA to 1080p (multi-resolution): the post-processing runs on a work grid of
about 960x540 pixels (work_size: half of a 1080p eye, the eye itself when it is smaller) and
the pixel-sized operators scale with the work height (work_params: 31x31 band / 9x9 core /
guided radius 4 at 540 lines), so a 1080p eye is processed exactly as before.

Evaluation (multi-config comparison, consistency metrics) lives in eval_alpha.py and
runs offline on dumped alphas, so it is not on the latency path.
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

import cv2
import numpy as np
import torch

import temporal_stereo as ts
from gpu_post import GPUPost
from seg import DEFAULT_CONFIG, DEFAULT_WEIGHTS, PersonSegmenter


def split_sbs(img):
    w = img.shape[1] // 2
    return img[:, :w], img[:, w:]


def down(x, size, interp=cv2.INTER_AREA):
    return cv2.resize(x, size, interpolation=interp)


WORK_PIXELS = 960 * 540
FLOW_KEYS = ("fbL", "ffL", "fbR", "ffR")


def work_size(W, H, work_pixels=WORK_PIXELS):
    """Work grid (w, h) for an eye of W x H: scale min(1, sqrt(work_pixels / (W H)))."""
    s = min(1.0, (work_pixels / float(W * H)) ** 0.5)
    return (int(W * s), int(H * s)), s


def _odd(x):
    return max(1, int(round((x - 1) / 2.0)) * 2 + 1)


def work_params(ws):
    """Pixel-sized operator sizes at work grid ws, relative to their 540-line values: person band
    ellipse 31, person core erosion 9, guided-filter radius 4."""
    k = ws[1] / 540.0
    return {"ellipse": _odd(31 * k), "core": _odd(9 * k), "gf_r": max(1, int(round(4 * k)))}


def nanpct(x, q, default):
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if x.size else default


class Timer:
    """Per-module wall time, accumulated per frame (a module may run several times per frame,
    e.g. once per eye). sync=True synchronizes CUDA around GPU modules (profiling mode)."""

    def __init__(self, sync=False):
        self.sync, self.t, self.frames = sync, {}, [{}]

    def new_frame(self):
        self.frames.append({})

    def clear(self):
        self.t, self.frames = {}, [{}]

    @contextmanager
    def __call__(self, key, gpu=False):
        if gpu and self.sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if gpu and self.sync:
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        self.t.setdefault(key, []).append(dt)
        cur = self.frames[-1]
        cur[key] = cur.get(key, 0.0) + dt

    def summary(self, skip=3):
        """Median over frames of the per-frame total of each module (ms/frame)."""
        fr = [f for f in self.frames if f][skip:] or [f for f in self.frames if f]
        keys = sorted({k for f in fr for k in f})
        return {k: float(np.median([f.get(k, 0.0) for f in fr])) for k in keys}


class SBSPortraitPipeline:
    def __init__(self, first_frame, bg_sbs, config_file=DEFAULT_CONFIG, weights=DEFAULT_WEIGHTS,
                 work_pixels=WORK_PIXELS, soft=(0.4, 0.6), gf_eps=1e-4, lam=0.7, gate=0.5, bg_margin=4.0,
                 mode="opt", seg=None, size_policy="official", profiles="exact", geo_threads=4,
                 pip=None, compose_kernel="triton", geo_late_ms=5.0, msda_plugin="builtin", trt_arena=True,
                 fp16_features=True, timer=None, person_kernel="cuda", post_kernels="triton", batch_eyes=False,
                 batch_decoder=False, trt_graph=False, gpu_lr_check=False):
        """mode: "opt" -- the optimized pipeline (TensorRT engines with dynamic-shape profiles,
        GPU pre / post-processing, CPU geometry overlapped in a worker thread); "ref" -- the
        reference: PyTorch FP32 model, torch person post-processing, CPU (OpenCV / numpy)
        post-processing and compositing, no overlap.
        batch_eyes: run both eyes in one TensorRT batch (opt only, supplied seg must match).
        batch_decoder: batch only the transformer decoder (opt only, supplied seg must match).
        trt_graph: replay TensorRT via a CUDA graph (fixed resolution, opt mode).
        gpu_lr_check: defer the disparity consistency test to the GPU after upload (opt mode).
        seg: an existing PersonSegmenter to share between pipelines (several videos / sizes in one
        process: the engines are loaded once); otherwise one is created (size_policy, profiles).
        bg_margin: background depth margin in pixels of a 1920-wide eye (scaled to the eye).
        geo_threads: the geometry worker can run the left / right SGBM matches and the left / right
        DIS flow pairs as this many concurrent tasks (own SGBM / DIS instances each; 1 = in turn).
        At 6 workers, also split the two directions of each DIS pair and parallelize from frame 1.
        On a fast GPU or for small eyes (native size policy) the GPU part can get shorter
        than the serial geometry, which then sets the frame time. By default parallel
        geometry costs 1-3 ms of GPU-path time through CPU contention when it is not needed, so it
        is switched on adaptively, when the geometry is clearly late: the GPU idles between the end
        of the segmentation and the arrival of the geometry for > geo_late_ms on average (5 ms:
        above the 2-3 ms the parallel tasks cost the GPU path). The idle time is measured with CUDA
        events (segmentation done -> an event recorded when the geometry returns), averaged from
        the 11th frame on (EMA 0.1); the main thread's wait is no criterion: it reaches the wait
        while the GPU is still segmenting. Measured steady idle: 676x504 ~2.5 ms (stays serial,
        parallel would cost 2.6 ms), 854x480 ~7 ms, 960x540 ~19 ms (switch).
        pip: picture-in-picture in the top-right corner of each eye, (H/8, W/8): None, "frame" (the
        local SBS input frame) or an SBS RGBA image (numpy (h, 2w, 4) u8, e.g. a 3D icon); placed at
        the person's disparity plus the background margin, so it is never behind the person.
        compose_kernel: compositing (+ PiP) implementation, see pip_compose.KINDS.
        msda_plugin: MSDA plugin of the pixel-decoder engine, "builtin" or "upstream" (see seg.py).
        trt_arena: the three engines share one ping-pong arena (seg.py / trt_common.TRTChain).
        fp16_features: FP16 backbone -> pixel decoder tensors (seg.py).
        person_kernel: fused person post-processing, "cuda" (person_cuda.py) or "triton"; ignored
        when seg is given (set it on the segmenter).
        post_kernels: warps and box filters of the alpha post-processing, "triton" or "torch"."""
        self.timer = timer or Timer()
        assert mode in ("opt", "ref")
        post, overlap = ("gpu", True) if mode == "opt" else ("cpu", False)
        L0, R0 = split_sbs(first_frame)
        self.H, self.W = L0.shape[:2]
        H, W = self.H, self.W
        self.ws, s = work_size(W, H, work_pixels)
        ws = self.ws
        self.params = prm = work_params(ws)
        self.soft, self.gf = soft, (prm["gf_r"], gf_eps)

        if batch_eyes and batch_decoder:
            raise ValueError("choose either batch_eyes or batch_decoder")
        self.batch_eyes = batch_eyes or batch_decoder
        if (self.batch_eyes or trt_graph or gpu_lr_check) and mode != "opt":
            raise ValueError("batching, trt_graph and gpu_lr_check require opt mode")
        self.gpu_lr_check = gpu_lr_check
        if seg is None:
            if mode == "opt":
                seg = PersonSegmenter(config_file, weights, precision="fp16", backbone="trt", fast_decoder=True,
                                      pixel_decoder="trt", decoder="trt", profiles=profiles, size_policy=size_policy,
                                      msda_plugin=msda_plugin, trt_arena=trt_arena, fp16_features=fp16_features,
                                      person_kernel=person_kernel, batch=2 if self.batch_eyes else 1,
                                      batch_decoder=batch_decoder, trt_graph=trt_graph)
            else:
                seg = PersonSegmenter(config_file, weights, precision="fp32", fused=False, size_policy=size_policy)
        self.seg = seg
        for _ in range(2):  # warm-up
            self.segment_eyes(L0, R0, record=False)

        gL0, gR0 = [cv2.cvtColor(down(x, ws), cv2.COLOR_BGR2GRAY) for x in (L0, R0)]
        min_d, num_d, _, _ = ts.estimate_disparity_range(gL0, gR0)
        self.stereo = ts.StereoEstimator(min_d, num_d)
        self.flow = ts.FlowEstimator()
        self.geo_threads = geo_threads if mode == "opt" else 1
        if self.geo_threads > 1:  # thread-private OpenCV matchers (not thread safe)
            self.stereo_r = ts.StereoEstimator(min_d, num_d)
            self.flow_r = ts.FlowEstimator()
            # At six workers the coordinator can upload completed maps while the others run.
            workers = 6 if self.geo_threads >= 6 else self.geo_threads - 1
            self.gpool = ThreadPoolExecutor(workers, thread_name_prefix="geo")
        self.geo_par = self.geo_threads >= 6
        if self.geo_par:
            self.forward_flows = (ts.FlowEstimator(), ts.FlowEstimator())
        self.late_ema = 0.0
        self.geo_late_ms = geo_late_ms
        self.frames = 0
        self.ema = {"L": ts.TemporalEMA(lam, gate=gate), "R": ts.TemporalEMA(lam, gate=gate)}

        # virtual background + depth placement (same as the benchmark)
        bgL, bgR = split_sbs(bg_sbs)
        bgL, bgR = down(bgL, (W, H), cv2.INTER_LINEAR), down(bgR, (W, H), cv2.INTER_LINEAR)
        gbL, gbR = [cv2.cvtColor(down(x, ws), cv2.COLOR_BGR2GRAY) for x in (bgL, bgR)]
        bmin, bnum, _, _ = ts.estimate_disparity_range(gbL, gbR)
        bd_l, _ = ts.StereoEstimator(bmin, bnum)(gbL, gbR)
        _, h0, _, _ = self.segment_eyes(L0, R0, record=False)
        dL0, _ = self.stereo(gL0, gR0)
        c = prm["core"]
        core = cv2.erode(h0.astype(np.uint8), np.ones((c, c), np.uint8)).astype(bool)
        person_p5 = nanpct(dL0[core], 5, 0.0) / s
        self.person_disp = nanpct(dL0[core], 50, 0.0)
        bg_p95 = nanpct(bd_l, 95, 0.0) / s
        self.bg_shift = max(0.0, bg_p95 - person_p5 + bg_margin * W / 1920.0)
        if self.bg_shift > 0:
            bgR = ts.warp_h(bgR, np.full((H, W), -self.bg_shift, np.float32))
        self.bgL, self.bgR = bgL, bgR
        self.prev_g = None
        self.post = post
        # render.ring.Presenter (OpenGL / Vulkan): the composite is written into its buffer and stays on
        # the GPU, process() then returns "out": None
        self.sink = None
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="geometry") if overlap else None
        self.pip = pip
        self.pip_lay = None
        if pip is not None:
            from pip_compose import pip_layout
            self.pip_disp = max(0.0, self.person_disp / s) + bg_margin * W / 1920.0
            self.pip_lay = pip_layout(H, W, self.pip_disp)
        if post == "gpu":
            from pip_compose import Composer
            bg_hwc = torch.from_numpy(np.ascontiguousarray(np.hstack([bgL, bgR]))).cuda()
            self.composer = Composer(H, W, ws, bg_hwc, kind=compose_kernel, src=pip,
                                     disparity=self.pip_disp if pip is not None else 0.0)
            self.gp = GPUPost(ws, bgL, bgR, soft=soft, gf=self.gf, lam=lam, gate=gate, person_disp=self.person_disp,
                              ellipse=prm["ellipse"], core=prm["core"], kernels=post_kernels)
            self.up_stream = torch.cuda.Stream()  # geometry results are uploaded from the worker thread

    # ------------------------------------------------------------------ stages
    def segment_eyes(self, L, R, record=True, gpu=False, pre=None):
        """Person prob / hard mask for both eyes at work resolution (numpy).

        Person-only inference evaluated directly on the work grid (seg.person), instead of
        the official full-res semantic + panoptic post-processing followed by a downscale.
        """
        tm = self.timer if record else Timer()
        if self.batch_eyes:
            left, right = self.seg.person([L, R], self.ws, timer=tm, return_numpy=not gpu, pre=pre)
            return [*left, *right]
        out = []
        for eye in (L, R):
            p = [pre[len(out) // 2]] if pre is not None else None
            prob, hard = self.seg.person([eye], self.ws, timer=tm, return_numpy=not gpu, pre=p)[0]
            out += [prob, hard]
        return out  # pL, hL, pR, hR

    def geometry(self, L, R):
        tm = self.timer
        with tm("geo.downscale"):
            Ls, Rs = down(L, self.ws), down(R, self.ws)
            gL, gR = cv2.cvtColor(Ls, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rs, cv2.COLOR_BGR2GRAY)
        with tm("geo.disparity"):
            dL, dR = self.stereo(gL, gR)
        with tm("geo.flow"):
            if self.prev_g is not None:
                fl = (self.flow.backward_with_validity(self.prev_g[0], gL),
                      self.flow.backward_with_validity(self.prev_g[1], gR))
            else:
                fl = ((None, None, None), (None, None, None))
        self.prev_g = (gL, gR)
        return gL, gR, dL, dR, fl

    def fill_disparity(self, dL, dR, pL, hL, pR, hR):
        with self.timer("alpha.disp_fill"):
            e, c = self.params["ellipse"], self.params["core"]
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))
            bandL = cv2.dilate((hL | (pL > 0.3)).astype(np.uint8), k).astype(bool)
            bandR = cv2.dilate((hR | (pR > 0.3)).astype(np.uint8), k).astype(bool)
            coreL = cv2.erode(hL.astype(np.uint8), np.ones((c, c), np.uint8)).astype(bool)
            self.person_disp = nanpct(dL[coreL], 50, self.person_disp)
            d_def = nanpct(dL, 50, 0.0)
            return (ts.fill_disparity(dL, bandL, self.person_disp, d_def),
                    ts.fill_disparity(dR, bandR, self.person_disp, d_def))

    def alpha(self, pL, pR, gL, gR, dLf, dRf, fl):
        tm = self.timer
        (fbL, vL, phL), (fbR, vR, phR) = fl
        with tm("alpha.soft"):
            sL, sR = ts.soft_alpha(pL, *self.soft), ts.soft_alpha(pR, *self.soft)
        with tm("alpha.guided"):
            guL, guR = ts.guided_filter(gL.astype(np.float32) / 255.0, sL, *self.gf), \
                ts.guided_filter(gR.astype(np.float32) / 255.0, sR, *self.gf)
        with tm("alpha.ema"):
            tL = self.ema["L"](guL, fbL, vL, phL)
            tR = self.ema["R"](guR, fbR, vR, phR)
        with tm("alpha.fusion"):
            aL = 0.5 * (tL + ts.warp_r2l(tR, dLf))
            aR = 0.5 * (tR + ts.warp_l2r(tL, dRf))
        return aL, aR

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
        if getattr(self, "gpool", None) is not None:
            self.gpool.shutdown()

    def compose(self, L, R, aL, aR):
        with self.timer("compose"):
            W, H = self.W, self.H
            AL = cv2.resize(aL, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
            AR = cv2.resize(aR, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
            cl = L.astype(np.float32) * AL + self.bgL.astype(np.float32) * (1.0 - AL)
            cr = R.astype(np.float32) * AR + self.bgR.astype(np.float32) * (1.0 - AR)
            out = np.hstack([cl, cr]).clip(0, 255).astype(np.uint8)
            if self.pip is not None:
                from pip_compose import apply_pip_cpu
                apply_pip_cpu(out, np.hstack([L, R]) if isinstance(self.pip, str) else self.pip, self.pip_lay)
            return out

    # ------------------------------------------------------------------ frame
    def process(self, frame):
        return self.process_gpu(frame) if self.post == "gpu" else self.process_cpu(frame)

    def process_gpu(self, frame):
        """CPU: decode-side downscale, SGBM disparity, raw DIS flows. GPU: segmentation, flow
        validity, disparity fill, soft / guided / EMA / fusion, 1080p compositing."""
        tm, gp = self.timer, self.gp
        L, R = split_sbs(frame)
        geo = self.pool.submit(self.cpu_geometry, L, R, True) if self.pool else None
        with tm("gpu.upload_frame"):
            frame_t = gp.pin.up("frame", frame)
        # model-input resize on the GPU from the uploaded frame (OpenCV INTER_AREA weights);
        # takes 7 ms of CPU work off the critical path and out of the OpenCV thread pool
        with tm("seg.preprocess"):
            pre = [self.seg.preprocess_gpu(frame_t[:, :self.W]), self.seg.preprocess_gpu(frame_t[:, self.W:])]
        pL, hL, pR, hR = self.segment_eyes(L, R, gpu=True, pre=pre)
        seg_done = torch.cuda.Event(enable_timing=True)
        seg_done.record()
        with tm("geo.wait"):  # time the GPU path waits for the CPU geometry (0 when fully hidden)
            gL, gR, dL, dR, flows, (dev, done) = geo.result() if geo else self.cpu_geometry(L, R, True)
            late_ms = 0.0
            if self.geo_threads > 1 and not self.geo_par and seg_done.query():
                # the stream is idle (nothing queued after the segmentation): an event recorded now
                # completes at once, its distance to seg_done is the GPU idle time = the lateness
                now = torch.cuda.Event(enable_timing=True)
                now.record()
                now.synchronize()
                late_ms = seg_done.elapsed_time(now)
            self.frames += 1
            if self.frames > 10:  # the first frames have transient spikes (5-19 ms even when hidden)
                self.late_ema = 0.9 * self.late_ema + 0.1 * late_ms
            if self.geo_threads > 1 and not self.geo_par and self.late_ema > self.geo_late_ms:
                self.geo_par = True  # geometry is on the critical path: run its parts concurrently
        with tm("gpu.post", gpu=True):
            cur = torch.cuda.current_stream()
            cur.wait_event(done)  # uploads ran on up_stream while the GPU was segmenting
            for x in dev:
                if x is not None:
                    x.record_stream(cur)
            gLt, gRt, dLt, dRt, fbL, ffL, fbR, ffR = dev
            if self.gpu_lr_check:
                dLt, dRt = gp.check_disparity(dLt, dRt)
            gLt, gRt = gLt.float(), gRt.float()
            if flows is not None:
                vL, phL = gp.flow_validity(self.prev_gt[0], gLt, fbL, ffL)
                vR, phR = gp.flow_validity(self.prev_gt[1], gRt, fbR, ffR)
            else:
                fbL = fbR = vL = vR = phL = phR = None
            self.prev_gt = (gLt, gRt)
            dLf, dRf = gp.fill_disparity(dLt, dRt, pL, hL, pR, hR)
            sL, sR = gp.soft_alpha(pL), gp.soft_alpha(pR)
            tL = gp.ema("L", gp.guided(gLt / 255.0, sL), fbL, vL, phL)
            tR = gp.ema("R", gp.guided(gRt / 255.0, sR), fbR, vR, phR)
            aL, aR = gp.fusion(tL, tR, dLf, dRf)
        with tm("gpu.compose+d2h", gpu=True):
            if self.sink is None:
                out = gp.pin.down("out", self.composer(frame_t, aL, aR))
            else:
                out = self.present(frame_t, aL, aR)
        return {"out": out, "aL": aL, "aR": aR, "pL": pL, "pR": pR, "hL": hL, "hR": hR}

    def present(self, frame_t, aL, aR):
        """Composite into the sink's buffer (zero-copy: the compose kernel's output pointer is the
        graphics API's memory) and publish it."""
        with self.timer("render.acquire"):  # blocks while every slot is waiting to be rendered
            dst = self.sink.begin()
        if self.sink.closed:
            return None
        own = self.composer.out
        if dst is not None:
            self.composer.out = dst
        self.sink.end(self.composer(frame_t, aL, aR))
        self.composer.out = own
        torch.cuda.current_stream().synchronize()
        return None

    def _six_way_geometry(self, gL, gR, upload):
        """Upload completed maps on one stream while slower OpenCV jobs are still running."""
        dev = {}
        defer_check = upload and self.gpu_lr_check

        def stage(key, array):
            if upload:
                with self.timer("geo.upload"), torch.cuda.stream(self.up_stream):
                    dev[key] = self.gp.pin.up(key, array)

        pg = self.prev_g
        jobs = {"dL": (self.stereo.left, gL, gR), "dR": (self.stereo_r.right, gL, gR)}
        if pg:
            # DIS has mutable pyramids. Each direction needs its own estimator.
            left_fw, right_fw = self.forward_flows
            jobs.update(fbL=(self.flow, gL, pg[0]), ffL=(left_fw, pg[0], gL),
                        fbR=(self.flow_r, gR, pg[1]), ffR=(right_fw, pg[1], gR))
        pending = {self.gpool.submit(*job): key for key, job in jobs.items()}
        stage("gL", gL)
        stage("gR", gR)
        maps = {}
        for future in as_completed(pending):
            key = pending[future]
            maps[key] = future.result()
            if defer_check or key in FLOW_KEYS:
                stage(key, maps[key])
            elif "dL" in maps and "dR" in maps:
                self.stereo.check(maps["dL"], maps["dR"])  # in place
                for k in ("dL", "dR"):
                    stage(k, maps[k])
        dL, dR = maps["dL"], maps["dR"]
        flows = tuple(maps[k] for k in FLOW_KEYS) if pg else None
        return dL, dR, flows, dev

    def cpu_geometry(self, L, R, upload=False):
        """Gray work-res images, SGBM disparities and raw DIS flows (fw + bw) for both eyes.
        upload: also copy them to the GPU on up_stream (pinned, async) right away, so the copies
        overlap the segmentation instead of following it; returns (tensors, done event) extra.
        With upload and gpu_lr_check, disparity maps are raw until process_gpu checks them."""
        tm = self.timer
        defer_check = upload and self.gpu_lr_check
        with tm("geo.downscale"):
            gL = cv2.cvtColor(down(L, self.ws), cv2.COLOR_BGR2GRAY)
            gR = cv2.cvtColor(down(R, self.ws), cv2.COLOR_BGR2GRAY)
        dev = None
        if self.geo_threads >= 6:
            with tm("geo.parallel"):
                dL, dR, flows, dev = self._six_way_geometry(gL, gR, upload)
        elif self.geo_par:
            with tm("geo.parallel"):
                pg = self.prev_g
                fr = self.gpool.submit(self.stereo_r.right, gL, gR)
                if pg:
                    ffl = self.gpool.submit(lambda: (self.flow(gL, pg[0]), self.flow(pg[0], gL)))
                    ffr = self.gpool.submit(lambda: (self.flow_r(gR, pg[1]), self.flow_r(pg[1], gR)))
                dL, dR = self.stereo.left(gL, gR), fr.result()
                if not defer_check:
                    dL, dR = self.stereo.check(dL, dR)
                flows = (*ffl.result(), *ffr.result()) if pg else None
        else:
            with tm("geo.disparity"):
                dL, dR = self.stereo.left(gL, gR), self.stereo.right(gL, gR)
                if not defer_check:
                    dL, dR = self.stereo.check(dL, dR)
            with tm("geo.flow"):
                flows = None
                if self.prev_g is not None:
                    pgL, pgR = self.prev_g
                    flows = (self.flow(gL, pgL), self.flow(pgL, gL), self.flow(gR, pgR), self.flow(pgR, gR))
        self.prev_g = (gL, gR)
        if not upload:
            return gL, gR, dL, dR, flows
        if dev is None:
            with tm("geo.upload"), torch.cuda.stream(self.up_stream):
                maps = dict(zip(FLOW_KEYS, flows or ()))
                maps.update(gL=gL, gR=gR, dL=dL, dR=dR)
                dev = {k: self.gp.pin.up(k, v) for k, v in maps.items()}
        done = torch.cuda.Event()
        done.record(self.up_stream)
        tensors = [dev["gL"], dev["gR"], dev["dL"], dev["dR"], *(dev.get(k) for k in FLOW_KEYS)]
        return gL, gR, dL, dR, flows, (tensors, done)

    def process_cpu(self, frame):
        L, R = split_sbs(frame)
        pL, hL, pR, hR = self.segment_eyes(L, R)
        gL, gR, dL, dR, fl = self.geometry(L, R)
        dLf, dRf = self.fill_disparity(dL, dR, pL, hL, pR, hR)
        aL, aR = self.alpha(pL, pR, gL, gR, dLf, dRf, fl)
        out = self.compose(L, R, aL, aR)
        return {"out": out, "aL": aL, "aR": aR, "pL": pL, "pR": pR, "hL": hL, "hR": hR}
