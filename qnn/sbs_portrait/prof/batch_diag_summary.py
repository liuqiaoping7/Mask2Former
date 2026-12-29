"""Summarize batch_diag traces. Operates on the fixed Swin-L 1080p plans, fails on unmatched layouts."""
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def signatures(kernels):
    return [(k["name"], tuple(k["grid"]), tuple(k["block"])) for k in kernels]


def family(name):
    for token, group in (("mha", "attention"), ("gemm", "gemm"), ("deformable", "msda"), ("__myl", "generated")):
        if token in name:
            return group
    return "other"


def summarize(folder, focus):
    pair = read(folder / "pair.json")
    times, grids = {}, {}
    for key in "bb1 pd1 td1 bb1 pd1 td1 bb2 pd2 td2".split():
        ref = read(folder / (key + ".json"))
        seq, pair = pair[:len(ref)], pair[len(ref):]
        assert signatures(seq) == signatures(ref)
        t = times.setdefault(key, Counter())
        for k in seq:
            t[family(k["name"])] += k["us"]
        if not focus:
            continue
        if key.startswith("bb"):
            mha = [i for i, k in enumerate(seq) if "_gemm_mha" in k["name"]]
            assert len(mha) == 24
            for idx, i in enumerate(mha):
                gemms = [i-1] + [j for j in range(i+1, i+7) if "xmma_gemm" in seq[j]["name"]][:3]
                assert len(gemms) == 4
                stage = 1 if idx < 2 else 2 if idx < 4 else 3 if idx < 22 else 4
                for label, j in zip(("qkv", "proj", "fc1", "fc2"), gemms):
                    k = seq[j]
                    assert "xmma_gemm" in k["name"]
                    tag = f"S{stage}.{label}"
                    t[tag] += k["us"]
                    if idx in (0, 4):
                        grids[key + "." + tag] = {f: k[f] for f in ("name", "grid", "block")}
        elif key.startswith("pd"):
            msda = [i for i,k in enumerate(seq) if "ms_deformable" in k["name"]]
            assert len(msda) == 6
            for i in msda[:5]:
                assert "xmma_gemm" in seq[i+6]["name"]
                t["linear2_norm2_first5"] += seq[i+6]["us"]
                if key == "pd2":
                    assert seq[i+7]["name"].startswith("__myl_AddCastMean")
                    t["linear2_norm2_first5"] += seq[i+7]["us"]
    assert not pair
    return {k: {name: round(value, 3) for name, value in v.items()} for k,v in times.items()}, grids


def compare(orig, detail):
    report = {}
    for key in "bb1 bb2 pd1 pd2 td1 td2".split():
        a, b = [signatures(read(folder / (key + ".json"))) for folder in (orig, detail)]
        matched = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        layers = read(detail / (key + ".layers.json"))["Layers"]
        record = {"original": len(a), "detailed": len(b), "matched": sum(x.size for x in matched)}
        if key.startswith("pd"):
            assert a == b
            record["linear2"] = [{"type": l["LayerType"], "tactic": l["TacticName"],
                                  "norm2_fused": "norm2/LayerNormalization" in l["Metadata"]}
                                 for l in layers if "linear2/MatMul" in l.get("Metadata", "")]
            assert len(record["linear2"]) == 6
        report[key] = record
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    orig = root / "orig"
    output = {"engine_comparison": compare(orig, root / "detail"), "traces_us": {}, "pressure_ms": {}}
    for run in ("orig", "orig2", "orig3", "small"):
        output["traces_us"][run], grids = summarize(root / run, run != "small")
        if run != "small":
            assert output.setdefault("launches", grids) == grids
            raw = read(root / run / "pressure.json")
            output["pressure_ms"][run] = {k: {s: round(median(vals), 5) for s,vals in by_size.items()}
                                           for k,by_size in raw.items()}
    print(json.dumps(output, indent=2))
