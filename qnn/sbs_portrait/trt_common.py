"""Dynamic-shape TensorRT engines with several optimization profiles (multi-resolution).

Eyes from VGA to 1080p give model inputs (padded to 32) from 480x640 to 800x1344. One engine
per stage covers all of them with a set of optimization profiles; TensorRT picks kernels per
profile for its `opt` shape, so a narrow profile around a frequent size (the 1080p input,
min = opt = max) runs like the former static engine while wider profiles cover the rest.

Profile sets (PROFILE_SETS): "exact" (default) -- one min = opt = max profile per discrete input
of the official / aligned size policies (768x1344 for 16:9, 800 x 1088..1344 for 4:3 .. 5:3,
768x1152) plus ranged buckets for anything else ("official" 768..800 x 1088..1344, "small"
480..608 lines, "mid" 608..800 lines; native policy); "multires" -- p1080 + the three ranged
buckets; "wide" -- a single profile 480x640 .. 800x1344 (comparison only).
Measured per eye (prof/profile_spike.py): exact profiles are as fast as the former static engine
(768x1344: 64.1 vs 63.6 ms) and 4-6% faster than a ranged bucket at the same shape; a single
wide profile is 3-16% slower than the buckets.

Profiles are given on the model input (H, W); each stage derives its input shapes from it:
  backbone      image (1, 3, H, W)
  pixel decoder res2..res5 (1, C_k, H / s_k, W / s_k), s = 4, 8, 16, 32
  decoder       ms0..ms2 NHWC at 1/32, 1/16, 1/8 and mask features (1, 256, H / 4, W / 4)

TRTRunner runs a plan on torch tensors:
  * picks the narrowest profile containing the input shapes (cached per shape),
  * one execution context per profile (created on first use); standalone calls: all contexts of all
    engines share one activation buffer (USER_MANAGED), grown to the largest profile actually used,
  * TRTChain: the backbone -> pixel decoder -> decoder chain in one ping-pong arena with only the live
    scratch and inter-stage tensors (exact per-shape scratch sizes),
  * one buffer per output sized for the largest shape of any profile; each call returns
    contiguous views of its first elements, so changing the resolution allocates nothing and
    the output addresses are set once per context; set_input_shape only when the shape changes,
  * calls from different streams are ordered (shared activation memory / outputs).
"""
import os
import time

import tensorrt as trt
import torch

DT = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}

# model input (padded) H x W: (min, opt, max)
PROFILES = {
    "p1080": ((768, 1344), (768, 1344), (768, 1344)),     # 1080p eyes (and any 16:9 eye >= 800 lines)
    "official": ((768, 1088), (800, 1216), (800, 1344)),  # shortest edge 800 (official test size), 4:3 .. 16:9
    "small": ((480, 640), (544, 960), (608, 1088)),       # native size, 480 .. 608 lines
    "mid": ((608, 800), (704, 1216), (800, 1344)),        # native size, 608 .. 800 lines
}
PROFILE_SETS = {
    "1080p": ("p1080",),
    "small": ("small",),  # benchmark the native 480..608 bucket without building unrelated profiles
    "official": ("p1080", "official"),
    "multires": ("p1080", "official", "small", "mid"),
    "wide": ("wide",),
}
PROFILES["wide"] = ((480, 640), (704, 1216), (800, 1344))  # one profile for everything (comparison)
# exact (min = opt = max) profiles for the discrete official-policy inputs of 4:3 .. 16:9 eyes:
# shortest edge 800 -> 800 x 1067..1333, padded 800 x 1088..1344; wider eyes -> 768 x 1344 (p1080)
for _w in range(1088, 1344 + 1, 32):
    PROFILES[f"o800x{_w}"] = ((800, _w),) * 3
PROFILES["a768x1152"] = ((768, 1152),) * 3  # size_policy "aligned": 4:3 .. 3:2 eyes
PROFILE_SETS["exact"] = ("p1080", *(f"o800x{w}" for w in range(1088, 1344 + 1, 32)), "a768x1152", "official", "small", "mid")


def with_batch(shapes, b):
    """Replace the leading (batch) dimension of every shape (engines are built for a fixed batch)."""
    return {k: (b, *v[1:]) for k, v in shapes.items()}


def profile_list(name_or_list):
    if isinstance(name_or_list, str):
        return [PROFILES[p] for p in PROFILE_SETS[name_or_list]]
    return list(name_or_list)


def plan_tag(profiles):
    """Short stable tag of a profile list for plan file names."""
    import hashlib

    return hashlib.sha1(repr([tuple(map(tuple, p)) for p in profiles]).encode()).hexdigest()[:8]


def build(onnx_path, plan, profiles, stage_shapes, fp16=True, in_dtypes=None, out_dtypes=None,
          configure=None, workspace_gb=2, plugins=False, batch=1, detailed=False, workspace_mb=None, log=print):
    """Parse onnx_path and build plan with one optimization profile per entry of `profiles`
    (model-input (min, opt, max) HxW); stage_shapes(H, W) -> {input name: shape}.
    configure(net, cfg): extra network / config edits (precision pins)."""
    cache_path = os.path.join(os.path.dirname(plan), "trt_timing.cache")
    t0 = time.time()
    logger = trt.Logger(trt.Logger.WARNING)
    if plugins:
        trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    for i in range(net.num_inputs):
        t = net.get_input(i)
        if in_dtypes and t.name in in_dtypes:
            t.dtype = in_dtypes[t.name]
    for i in range(net.num_outputs):
        t = net.get_output(i)
        if out_dtypes and t.name in out_dtypes:
            t.dtype = out_dtypes[t.name]
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, (workspace_mb << 20) if workspace_mb else (workspace_gb << 30))
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    else:  # strict FP32 (conversion checks): no TF32 tactics
        cfg.clear_flag(trt.BuilderFlag.TF32)
    if detailed:  # per-layer precision / formats visible to the engine inspector
        cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if configure:
        configure(net, cfg)
    for lo, opt, hi in profiles:
        p = builder.create_optimization_profile()
        s_lo, s_opt, s_hi = (stage_shapes(*x) if batch == 1 else with_batch(stage_shapes(*x), batch) for x in (lo, opt, hi))
        for name in s_lo:
            p.set_shape(name, s_lo[name], s_opt[name], s_hi[name])
        cfg.add_optimization_profile(p)
    cache = cfg.create_timing_cache(open(cache_path, "rb").read() if os.path.exists(cache_path) else b"")
    cfg.set_timing_cache(cache, ignore_mismatch=False)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("TensorRT engine build failed")
    with open(plan, "wb") as f:
        f.write(ser)
    with open(cache_path, "wb") as f:
        f.write(cfg.get_timing_cache().serialize())
    log(f"[trt] built {plan} ({ser.nbytes / 2**20:.0f} MB, {len(profiles)} profiles) in {time.time() - t0:.0f} s")


class _Pool:
    """One activation buffer shared by every context of every engine (stages run in sequence)."""

    def __init__(self):
        self.buf, self.ctxs, self.last = None, [], None

    def ensure(self, size):
        if self.buf is None or self.buf.numel() < size:
            torch.cuda.synchronize()
            self.buf = None  # free the old block first (no old + new peak, no stale cached block)
            torch.cuda.empty_cache()
            self.buf = torch.empty(size, dtype=torch.uint8, device="cuda")
            for ctx in self.ctxs:
                ctx.set_device_memory(self.buf.data_ptr(), self.buf.numel())

    def register(self, ctx):
        ctx.set_device_memory(self.buf.data_ptr(), self.buf.numel())
        self.ctxs.append(ctx)

    def order(self, stream):
        if self.last is not None and self.last != stream:
            stream.wait_stream(self.last)
        self.last = stream


POOL = _Pool()


def release():
    """Drop the shared activation buffer (tests building several engines in one process)."""
    global POOL
    POOL = _Pool()
    torch.cuda.empty_cache()


class TRTRunner:
    def __init__(self, plan, plugins=False):
        self.logger = trt.Logger(trt.Logger.WARNING)
        if plugins:
            trt.init_libnvinfer_plugins(self.logger, "")
        with open(plan, "rb") as f:
            self.engine = e = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        names = [e.get_tensor_name(i) for i in range(e.num_io_tensors)]
        self.inputs = [n for n in names if e.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.in_dtype = {n: DT[e.get_tensor_dtype(n)] for n in self.inputs}
        self.out_dtype = {n: DT[e.get_tensor_dtype(n)] for n in self.outputs}
        n_prof = e.num_optimization_profiles
        self.ranges = [{n: e.get_tensor_profile_shape(n, p) for n in self.inputs} for p in range(n_prof)]
        self.pool = POOL  # grown when a profile's context is created (not to the largest profile up front)
        # output sizes at every profile's max shapes, from one probe context switched through the
        # profiles; the execution contexts are created on first use (each holds host memory: all
        # 3 x 14 of the "exact" set cost ~2 GB of RSS)
        stream = torch.cuda.current_stream()
        numel = {n: 0 for n in self.outputs}
        probe = e.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        for p in range(n_prof):
            probe.set_optimization_profile_async(p, stream.cuda_stream)
            stream.synchronize()
            for n in self.inputs:
                probe.set_input_shape(n, self.ranges[p][n][2])
            for n in self.outputs:
                numel[n] = max(numel[n], _vol(probe.get_tensor_shape(n)))
        del probe
        self.numel = numel
        self.buf = None  # standalone calls only (allocated on first use); TRTChain places outputs itself
        self.ctx = [None] * n_prof
        self.cur = [None] * n_prof        # input shapes currently set on each context
        self.out_shape = [None] * n_prof
        self.pick_cache = {}
        self.switches = 0  # set_input_shape events (resolution changes), for the multi-res stats

    def profile_for(self, shapes):
        """Narrowest profile (smallest max - min volume) whose range contains all input shapes."""
        if shapes in self.pick_cache:
            return self.pick_cache[shapes]
        best, best_v = None, None
        for p, rng in enumerate(self.ranges):
            ok = all(all(lo <= s <= hi for s, lo, hi in zip(shp, rng[n][0], rng[n][2])) for n, shp in zip(self.inputs, shapes))
            if not ok:
                continue
            v = sum(_vol(rng[n][2]) - _vol(rng[n][0]) for n in self.inputs)
            if best is None or v < best_v:
                best, best_v = p, v
        if best is None:
            raise ValueError(f"no optimization profile covers {dict(zip(self.inputs, shapes))}; ranges {self.ranges}")
        self.pick_cache[shapes] = best
        return best

    def __call__(self, feeds):
        stream = torch.cuda.current_stream()
        self.pool.order(stream)
        xs = [feeds[n].to(self.in_dtype[n]).contiguous() for n in self.inputs]
        shapes = tuple(tuple(x.shape) for x in xs)
        p = self.profile_for(shapes)
        if self.buf is None:
            self.buf = {n: torch.empty(self.numel[n], dtype=self.out_dtype[n], device="cuda") for n in self.outputs}
        ctx = self.ctx[p]
        if ctx is None:
            ctx = self.ctx[p] = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_optimization_profile_async(p, stream.cuda_stream)
            self.pool.ensure(self.engine.get_device_memory_size_for_profile_v2(p))
            self.pool.register(ctx)
            for n in self.outputs:
                ctx.set_tensor_address(n, self.buf[n].data_ptr())
        if self.cur[p] != shapes:
            for n, s in zip(self.inputs, shapes):
                ctx.set_input_shape(n, s)
            self.cur[p] = shapes
            self.out_shape[p] = {n: tuple(ctx.get_tensor_shape(n)) for n in self.outputs}
            self.switches += 1
        for n, x in zip(self.inputs, xs):
            ctx.set_tensor_address(n, x.data_ptr())
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        for x in xs:
            x.record_stream(stream)
        # views of the shared output buffers: consume them before the next call of this engine
        return {n: self.buf[n][:_vol(s)].view(s) for n, s in self.out_shape[p].items()}


def _vol(s):
    v = 1
    for d in s:
        v *= d
    return v


class TRTChain:
    """A linear chain of engines (stage i's inputs are stage i-1's outputs, e.g. backbone -> pixel decoder
    -> decoder) in one ping-pong arena that holds every stage's scratch (activation) memory and every
    inter-stage tensor.

    Live data while stage i runs: its inputs (stage i-1's outputs), its scratch and its outputs; the
    previous stage's scratch and everything older are dead. So stages alternate the arena end their
    outputs go to (even stages: bottom, odd stages: top) and put their scratch between the inputs and the
    outputs:
        stage 0:  [ out0 | scratch0 ................. ]
        stage 1:  [ out0 | scratch1 ........ | out1 ]      (scratch1 reuses scratch0)
        stage 2:  [ out2 | scratch2 ........ | out1 ]      (out2 reuses out0, scratch2 reuses both)
    arena = max_i (|out_{i-1}| + |scratch_i| + |out_i|), with the scratch size TensorRT reports for the
    current shapes (update_device_memory_size_for_shapes, not the profile maximum). Versus a shared pool of
    the largest profile scratch plus separate max-shape output buffers, this keeps only what is live. The
    arena grows when a new input size needs more. Outputs of the last stage are views into the arena:
    consume them (same stream) before the next call. Inter-stage hand-off is zero-copy, so a stage's input
    dtype must equal the previous stage's output dtype.

    links[i] (i >= 1): {input name of stage i: output name of stage i-1}.
    batch_decoder runs the first two stages per eye and writes the two sets of features
    directly into the batch-2 decoder inputs, with no concatenation or second arena.
    cuda_graph replays the chain from a stable input buffer on a non-default stream.
    It captures again on each resolution change, so use it for fixed-size videos."""

    ALIGN = 512  # setDeviceMemory requires 512-byte aligned scratch (outputs need 256)

    def __init__(self, runners, links, batch_decoder=False, cuda_graph=False):
        self.runners, self.links = runners, links
        self.cuda_graph = cuda_graph
        self.graph = None
        self.batch_decoder = batch_decoder
        if batch_decoder and len(runners) != 3:
            raise ValueError("batch_decoder requires backbone, pixel decoder and decoder")
        # (stage, eye) in stream order. Only the final decoder consumes both eyes.
        self.calls = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0)) if batch_decoder else tuple(
            (i, 0) for i in range(len(runners)))
        self.arena, self.version = None, 0
        self.layouts, self.bound = {}, {}
        # own execution contexts: a context keeps the device memory and tensor addresses it was given,
        # so sharing them with standalone TRTRunner calls silently corrupts those calls
        self.ctxs = [[None] * len(r.ctx) for r in runners]
        for i in range(1, len(runners)):
            for a, b in links[i].items():
                assert runners[i].in_dtype[a] == runners[i - 1].out_dtype[b], f"stage {i} input {a}: dtype differs"

    def _al(self, n):
        return -(-int(n) // self.ALIGN) * self.ALIGN

    def _ctx(self, i, p, stream):
        ctx = self.ctxs[i][p]
        if ctx is None:
            ctx = self.ctxs[i][p] = self.runners[i].engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_optimization_profile_async(p, stream.cuda_stream)
        return ctx

    def _layout(self, x_shape, stream):
        if self.batch_decoder:
            if x_shape[0] != 2:
                raise ValueError("batch_decoder requires two input eyes")
            x_shape = (1, *x_shape[1:])
        st, shapes_in = [], {self.runners[0].inputs[0]: x_shape}
        for i, r in enumerate(self.runners):
            shapes = tuple(tuple(shapes_in[n]) for n in r.inputs)
            p = r.profile_for(shapes)
            ctx = self._ctx(i, p, stream)
            for n, sh in zip(r.inputs, shapes):
                ctx.set_input_shape(n, sh)
            outs = {n: tuple(ctx.get_tensor_shape(n)) for n in r.outputs}
            if self.batch_decoder and i == 1:
                if any(sh[0] != 1 for sh in outs.values()):
                    raise ValueError("expected batch-1 pixel decoder features")
                outs = with_batch(outs, 2)
            sizes = {n: _vol(sh) * r.out_dtype[n].itemsize for n, sh in outs.items()}
            nbytes = {n: self._al(size) for n, size in sizes.items()}
            # No padding is allowed between eyes. Each binding must be 256-byte aligned.
            if self.batch_decoder and i == 1 and sizes != nbytes:
                raise ValueError("unaligned pixel decoder feature stride")
            st.append({"p": p, "shapes": shapes, "outs": outs, "nbytes": nbytes, "out_size": sum(nbytes.values()),
                       "scratch": self._al(ctx.update_device_memory_size_for_shapes())})
            self.bound.pop((i, p), None)  # shapes changed on this context: rebind on the next call
            if i + 1 < len(self.runners):
                shapes_in = {a: outs[b] for a, b in self.links[i + 1].items()}
        total = max((st[i - 1]["out_size"] if i else 0) + s["scratch"] + s["out_size"] for i, s in enumerate(st))
        if self.batch_decoder:
            # Left features at the top must survive the right-eye backbone scratch.
            total = max(total, st[0]["out_size"] + st[0]["scratch"] + st[1]["out_size"])
        for i, s in enumerate(st):
            bottom = i % 2 == 0
            prev = st[i - 1]["out_size"] if i else 0
            o = 0 if bottom else total - s["out_size"]
            s["out_off"] = {}
            for n in s["outs"]:
                s["out_off"][n] = o
                o += s["nbytes"][n]
            s["scratch_off"] = s["out_size"] if bottom else prev
        return {"total": total, "stages": st}

    def __call__(self, x):
        stream = torch.cuda.current_stream()
        POOL.order(stream)
        r0 = self.runners[0]
        x = x.to(r0.in_dtype[r0.inputs[0]]).contiguous()
        if not self.cuda_graph:
            return self._execute(x, stream)
        x.record_stream(stream)  # input may originate on a different stream
        if self.graph is None or x.shape != self.graph_input.shape:
            # TensorRT graphs depend on the context, shapes and all binding addresses.
            # Drop the old capture before rebinding a context or growing the arena.
            if self.graph is not None:
                stream.synchronize()
                self.graph = self.graph_output = None
            self.graph_input = x.clone()
            self._execute(self.graph_input, stream)  # flush shape changes outside capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.graph_output = self._execute(self.graph_input, stream)
            self.graph = graph
        else:
            self.graph_input.copy_(x)
        self.graph.replay()
        return self.graph_output

    def _execute(self, x, stream):
        key = tuple(x.shape)
        lay = self.layouts.get(key)
        if lay is None:
            lay = self.layouts[key] = self._layout(key, stream)
        if self.arena is None or self.arena.numel() < lay["total"]:
            torch.cuda.synchronize()
            self.arena = None
            torch.cuda.empty_cache()
            self.arena = torch.empty(lay["total"], dtype=torch.uint8, device="cuda")
            self.version += 1
        base = self.arena.data_ptr()
        st = lay["stages"]
        for i, eye in self.calls:
            r, s = self.runners[i], st[i]
            ctx = self.ctxs[i][s["p"]]
            tag = (key, self.version)
            if self.bound.get((i, s["p"])) != tag:
                for n, sh in zip(r.inputs, s["shapes"]):
                    ctx.set_input_shape(n, sh)
                # Revisit a cached layout after a larger shape on the same context. TRT
                # retains the last computed activation size until explicitly refreshed.
                if ctx.update_device_memory_size_for_shapes() > s["scratch"]:
                    raise RuntimeError(f"stage {i} scratch exceeds cached arena layout")
                ctx.set_device_memory(base + s["scratch_off"], s["scratch"])
                for n, off in s["out_off"].items():
                    ctx.set_tensor_address(n, base + off)
                if i:
                    for a, b in self.links[i].items():
                        ctx.set_tensor_address(a, base + st[i - 1]["out_off"][b])
                self.bound[(i, s["p"])] = tag
                r.switches += 1
            if i == 0:
                ctx.set_tensor_address(r.inputs[0], x[eye].data_ptr() if eye else x.data_ptr())
            elif self.batch_decoder and i == 1:
                for n, off in s["out_off"].items():
                    ctx.set_tensor_address(n, base + off + eye * (s["nbytes"][n] // 2))
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        x.record_stream(stream)
        r, s = self.runners[-1], st[-1]
        return {n: self.arena[s["out_off"][n]:s["out_off"][n] + s["nbytes"][n]].view(r.out_dtype[n])[:_vol(sh)].view(sh)
                for n, sh in s["outs"].items()}
