#!/usr/bin/env python3
"""Export, build and compare an isolated pi05 FP8 + BF16/FP32 deployment.

Run with OpenPI's .venv and PYTHONPATH=src:.; every output directory must be new.
The optional FP16 controls are new artifacts too; legacy code/plans are untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from deploy.tensorrt.common import (
    DEFAULT_CONFIG, DENOISE_KV_LEN, EXPERT_WIDTH, HEAD_DIM, NUM_KV_HEADS,
    NUM_LAYERS, PREFIX_LEN, SUFFIX_LEN, VLM_WIDTH, export_onnx, load_pi05_pytorch,
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_sample(path, device, action_dim=32):
    from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS

    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in
                ("images", "img_masks", "lang_tokens", "lang_masks", "noise", "ref_actions")}
    tensor = lambda a: torch.from_numpy(np.asarray(a).copy()).to(device)
    images = [tensor(a[None]) for a in data["images"]]
    masks = [tensor(np.array([m], dtype=bool)) for m in data["img_masks"]]
    obs = SimpleNamespace(
        images=dict(zip(IMAGE_KEYS, images, strict=True)),
        image_masks=dict(zip(IMAGE_KEYS, masks, strict=True)),
        tokenized_prompt=tensor(data["lang_tokens"][None]),
        tokenized_prompt_mask=tensor(data["lang_masks"][None]),
        # pi05 has state encoded in the prompt; continuous state is not consumed.
        state=torch.zeros((1, action_dim), device=device),
        token_ar_mask=None, token_loss_mask=None,
    )
    return obs, tensor(data["noise"][None]), data["ref_actions"]


def verify_preprocessing(model, obs):
    actual = model._preprocess_observation(obs, train=False)
    expected = (list(obs.images.values()), list(obs.image_masks.values()),
                obs.tokenized_prompt, obs.tokenized_prompt_mask)
    for got, want in zip(actual[:4], expected, strict=True):
        aa, bb = (got, want) if isinstance(want, list) else ([got], [want])
        if not all(torch.equal(a, b) for a, b in zip(aa, bb, strict=True)):
            raise ValueError("Preprocessing changed saved inputs")


def source_info(export):
    summary = json.loads((export / "summary.json").read_text())
    checkpoint = Path(summary["checkpoint"]["path"])
    if sha(checkpoint) != summary["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint does not match saved L0")
    return checkpoint, {"checkpoint": summary["checkpoint"],
                        "export": str(export.resolve()),
                        "config_sha256": sha(export / "config.json"),
                        "summary_sha256": sha(export / "summary.json")}


def inspect_onnx(path, *, bf16):
    """Fail closed on missing FP8 QDQ, wrong I/O or an unexpected FP16 tensor."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    types = Counter(t.data_type for t in graph.initializer)
    io = {v.name: v.type.tensor_type.elem_type for v in [*graph.input, *graph.output]}
    types.update(io.values())
    types.update(v.type.tensor_type.elem_type for v in graph.value_info)
    qtypes, qcount, dqcount = [], 0, 0
    for node in graph.node:
        qcount += node.op_type == "QuantizeLinear" or (
            node.domain == "trt" and node.op_type == "TRT_FP8QuantizeLinear")
        dqcount += node.op_type == "DequantizeLinear" or (
            node.domain == "trt" and node.op_type == "TRT_FP8DequantizeLinear")
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                types[attr.t.data_type] += 1
            if node.op_type == "Cast" and attr.name == "to":
                types[attr.i] += 1
    # Zero-point types bind Q/DQ to FP8 rather than merely counting QDQ nodes.
    tensor_types = {t.name: t.data_type for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    tensor_types[node.output[0]] = attr.t.data_type
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            qtypes.append(tensor_types.get(node.input[2]) if len(node.input) > 2 else None)
        elif node.domain == "trt" and node.op_type == "TRT_FP8QuantizeLinear":
            # The installed ModelOpt exporter emits NVIDIA's explicitly FP8 QDQ ops.
            qtypes.append(onnx.TensorProto.FLOAT8E4M3FN)
    if not qcount or not dqcount or any(t != onnx.TensorProto.FLOAT8E4M3FN for t in qtypes):
        raise ValueError(f"Expected explicit FP8 E4M3 QDQ: {qcount=}, {dqcount=}, {qtypes=}")
    # Check both operands of every live transformer projection. Attention-score
    # MatMuls and the AdaRMS dense layers intentionally retain floating point.
    producers = {output: n for n in graph.node for output in n.output}
    live = {v.name for v in graph.output}
    covered = Counter()
    for n in reversed(graph.node):
        if live.isdisjoint(n.output):
            continue
        live.update(n.input)
        if n.op_type not in ("MatMul", "Gemm"):
            continue
        match = re.search(r"/(q|k|v|o|gate|up|down)_proj(?:_(\d+))?/[^/]+$", n.name)
        if not match:
            continue
        for tensor in n.input[:2]:
            op = producers.get(tensor)
            while op is not None and op.op_type in ("Cast", "Transpose", "Identity", "Reshape"):
                op = producers.get(op.input[0])
            if op is None or (op.domain, op.op_type) not in (
                ("", "DequantizeLinear"), ("trt", "TRT_FP8DequantizeLinear")
            ):
                raise ValueError(f"Missing FP8 dequantization on {n.name}: {tensor}")
            q = producers.get(op.input[0])
            if q is None or (q.domain, q.op_type) not in (
                ("", "QuantizeLinear"), ("trt", "TRT_FP8QuantizeLinear")
            ):
                raise ValueError(f"Missing FP8 quantizer on {n.name}: {tensor}")
        covered[(match[1], int(match[2] or 0))] += 1
    prefix = "inputs_embeds" in io
    expected_projections = Counter(
        (proj, layer) for layer in range(NUM_LAYERS)
        for proj in ("q", "k", "v", "o", "gate", "up", "down")
        if not prefix or layer < NUM_LAYERS - 1 or proj in ("k", "v")
    )
    if covered != expected_projections:
        raise ValueError(f"Unexpected live FP8 projection coverage: {covered - expected_projections=}, "
                         f"{expected_projections - covered=}")
    if bf16 and types[onnx.TensorProto.FLOAT16]:
        raise ValueError("Unexpected FP16 tensor or Cast in BF16 graph")
    expected = onnx.TensorProto.BFLOAT16 if bf16 else onnx.TensorProto.FLOAT16
    primary = "inputs_embeds" if "inputs_embeds" in io else "suffix_embs"
    if io.get(primary) != expected or io.get("past_kv") != expected:
        raise ValueError(f"Wrong transformer I/O types: {io}")
    if bf16 and not types[onnx.TensorProto.FLOAT]:
        raise ValueError("Required FP32 computation disappeared")
    onnx.checker.check_model(str(path))
    return {"io": {k: onnx.TensorProto.DataType.Name(v) for k, v in io.items()},
            "declared_types": {onnx.TensorProto.DataType.Name(k): v for k, v in types.items()},
            "live_fp8_projections": sum(covered.values()), "quantize_nodes": qcount, "dequantize_nodes": dqcount}


def export_segment(model, scope, out, *, bf16):
    from deploy.tensorrt.pipeline.fp8.wrappers import PrefixWrapper, DenoiseWrapper

    device = next(model.parameters()).device
    dtype = torch.bfloat16 if bf16 else torch.float16
    suffix = "mtqfp8_bf16" if bf16 else "mtqfp8_fp16_control"
    path = out / f"{scope}_{suffix}.onnx"
    if scope == "prefix":
        wrapper = PrefixWrapper(model.paligemma_with_expert.paligemma.language_model)
        inputs = (torch.zeros(1, PREFIX_LEN, VLM_WIDTH, device=device, dtype=dtype),
                  torch.zeros(1, 1, PREFIX_LEN, PREFIX_LEN, device=device, dtype=dtype),
                  torch.arange(PREFIX_LEN, device=device, dtype=torch.int32)[None])
        names, outputs = ["inputs_embeds", "attention_mask", "position_ids"], ["past_kv"]
    else:
        wrapper = DenoiseWrapper(model.paligemma_with_expert.gemma_expert.model)
        inputs = (torch.zeros(1, SUFFIX_LEN, EXPERT_WIDTH, device=device, dtype=dtype),
                  torch.zeros(1, 1, SUFFIX_LEN, DENOISE_KV_LEN, device=device, dtype=dtype),
                  (PREFIX_LEN + torch.arange(SUFFIX_LEN, device=device, dtype=torch.int32))[None],
                  torch.zeros(1, EXPERT_WIDTH, device=device, dtype=torch.float32 if bf16 else dtype),
                  torch.zeros(1, NUM_LAYERS, 2, NUM_KV_HEADS, PREFIX_LEN, HEAD_DIM,
                              device=device, dtype=dtype))
        names = ["suffix_embs", "attention_mask", "position_ids", "adarms_cond", "past_kv"]
        outputs = ["suffix_hidden"]
    export_onnx(wrapper, inputs, path, names, outputs)
    result = inspect_onnx(path, bf16=bf16)
    result["files"] = {p.name: sha(p) for p in (path, path.with_name(path.name + ".data")) if p.exists()}
    return result


def calibration_samples(directory, count):
    suites = {}
    for path in sorted(directory.glob("sample_*.npz")):
        with np.load(path, allow_pickle=False) as sample:
            suite = str(sample["suite"].item()) if "suite" in sample else ""
        suites.setdefault(suite, []).append(path)
    # Round-robin keeps small calibration runs representative across suites.
    return [paths[i] for i in range(max(map(len, suites.values()), default=0))
            for paths in suites.values() if i < len(paths)][:count]


def export_command(args):
    import modelopt.torch.quantization as mtq

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for calibration and export")
    if args.num_calib <= 0:
        raise ValueError("num-calib must be positive")
    checkpoint, provenance = source_info(args.openpi_out)
    cfg = json.loads((args.openpi_out / "config.json").read_text())
    samples = calibration_samples(args.openpi_out / "samples", args.num_calib)
    if len(samples) != args.num_calib:
        raise ValueError("Not enough calibration samples")
    out = new_directory(args.out_dir)
    model, _ = load_pi05_pytorch(checkpoint.parent, args.device, args.config_name)
    if not model.pi05 or (model.config.action_horizon, model.config.action_dim) != (10, 32):
        raise ValueError("This static export supports pi05 horizon=10, action_dim=32 only")
    before = {n: str(p.dtype) for n, p in model.named_parameters()}
    if "torch.float16" in before.values():
        raise ValueError("Original model already contains FP16 parameters")
    spec = importlib.util.spec_from_file_location("bf16_quant_recipe",
        ROOT / "deploy/tensorrt/pipeline/fp8/experiments/run_step2_mtq_fakequant.py")
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    quant_cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for pattern in recipe._scope_disable_patterns(args.scope):
        recipe._append_disable(quant_cfg, pattern)

    def calibrate(mdl):
        with torch.no_grad():
            for i, path in enumerate(samples):
                obs, noise, _ = load_sample(path, args.device)
                verify_preprocessing(mdl, obs)
                mdl.sample_actions(args.device, obs, noise=noise, num_steps=cfg["num_steps"])
                print(f"[calibrate] {args.scope} {i+1}/{len(samples)} {path.name}", flush=True)

    mtq.quantize(model, quant_cfg, forward_loop=calibrate)
    if before != {n: str(p.dtype) for n, p in model.named_parameters()}:
        raise ValueError("Quantization changed original parameter dtypes")
    amax = {n: m.amax.detach().float().cpu().tolist() for n, m in model.named_modules()
            if getattr(m, "is_enabled", False) and getattr(m, "amax", None) is not None}
    if not amax:
        raise ValueError("No calibrated quantizers")
    manifest = {**provenance, "scope": args.scope, "config_name": args.config_name,
                "torch": torch.__version__, "calibration": {p.name: sha(p) for p in samples},
                "parameter_dtypes": before, "amax": amax,
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                    (Path(__file__), ROOT / "deploy/tensorrt/pipeline/fp8/wrappers.py",
                     ROOT / "deploy/tensorrt/pipeline/fp8/experiments/run_step2_mtq_fakequant.py")},
                "variants": {}}
    manifest["variants"]["bf16"] = export_segment(model, args.scope, out, bf16=True)
    if args.fp16_control:
        # New control only. Original FP16 code, ONNX files and plans are never touched.
        model.to(dtype=torch.float16)
        manifest["variants"]["fp16_control"] = export_segment(model, args.scope, out, bf16=False)
        manifest["control_amax"] = {
            n: m.amax.detach().float().cpu().tolist() for n, m in model.named_modules()
            if getattr(m, "is_enabled", False) and getattr(m, "amax", None) is not None}
        if manifest["control_amax"] != amax:
            raise ValueError("FP16 control changed calibration amax")
    write_json(out / "manifest.json", manifest)
    print(f"[export] Complete: {out}", flush=True)


def build_command(args):
    source = args.onnx_root
    manifests = {s: json.loads((source / s / "manifest.json").read_text()) for s in ("prefix", "denoise")}
    variants = ("bf16", "fp16_control") if args.fp16_control else ("bf16",)
    entries = []
    for segment, manifest in manifests.items():
        for variant in variants:
            info = manifest["variants"][variant]
            for name, digest in info["files"].items():
                if sha(source / segment / name) != digest:
                    raise ValueError(f"ONNX hash mismatch: {name}")
            suffix = "mtqfp8_bf16" if variant == "bf16" else "mtqfp8_fp16_control"
            path = source / segment / f"{segment}_{suffix}.onnx"
            inspect_onnx(path, bf16=variant == "bf16")
            entries.append((segment, variant, path))
    out = new_directory(args.out_dir)
    (out / "engines").mkdir()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(args.trt_root / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    exe = args.trt_root / "bin/trtexec"
    help_text = subprocess.run([str(exe), "--help"], env=env, capture_output=True, text=True, check=True).stdout
    info = {"exports": manifests, "engines": {}, "trtexec": str(exe.resolve())}
    for segment, variant, path in entries:
        engine = out / "engines" / (path.stem + ".plan")
        cmd = [str(exe), f"--onnx={path}", f"--saveEngine={engine}", "--skipInference",
               f"--builderOptimizationLevel={args.optimization_level}", "--profilingVerbosity=detailed",
               f"--exportLayerInfo={out / (path.stem + '.layers.json')}"]
        if "--stronglyTyped" in help_text:
            cmd.append("--stronglyTyped")
        print(f"[build] {segment} {variant}", flush=True)
        with (out / (path.stem + ".build.log")).open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not engine.is_file():
            raise RuntimeError(f"No engine generated: {engine}")
        info["engines"][engine.name] = {"sha256": sha(engine), "command": cmd}
        write_json(out / "build_manifest.json", info)
    print(f"[build] Complete: {out}", flush=True)


def metrics(ref, value):
    if ref.shape != value.shape or not np.isfinite(ref).all() or not np.isfinite(value).all():
        raise ValueError("Invalid action shape or nonfinite output")
    a, b = ref.astype(np.float64).ravel(), value.astype(np.float64).ravel()
    return {"rmse": float(np.sqrt(np.mean((a-b)**2))), "max_abs": float(np.max(np.abs(a-b)))}


def validate_build_contract(build, *, fp16_control):
    exports = build.get("exports", {})
    if set(exports) != {"prefix", "denoise"}:
        raise ValueError("Build manifest must describe both Prefix and Denoise")
    configs = {m.get("config_name") for m in exports.values()}
    if len(configs) != 1 or not next(iter(configs)):
        raise ValueError("Prefix/Denoise model configurations disagree or are missing")
    variants = ["mtqfp8_bf16"]
    if fp16_control:
        variants.append("mtqfp8_fp16_control")
    required = {f"{segment}_{variant}.plan" for segment in exports for variant in variants}
    missing = required - set(build.get("engines", {}))
    if missing:
        raise ValueError(f"Unverified engines missing from build manifest: {sorted(missing)}")
    return next(iter(configs))


def grouped_rmse(rows, variants):
    groups = {}
    for split in ("calibration", "held_out"):
        members = [row for row in rows if row["split"] == split]
        groups[split] = {
            "n_samples": len(members),
            "mean_rmse": {v: float(np.mean([row[v]["rmse"] for row in members])) if members else None
                          for v in variants},
        }
    return groups


def compare_command(args):
    from deploy.tensorrt.pipeline.fp8_bf16.sampler import Bf16Fp8ActionSampler

    checkpoint, provenance = source_info(args.openpi_out)
    build = json.loads((args.artifact_dir / "build_manifest.json").read_text())
    config_name = validate_build_contract(build, fp16_control=args.fp16_control)
    for segment, manifest in build["exports"].items():
        if manifest["checkpoint"]["sha256"] != provenance["checkpoint"]["sha256"]:
            raise ValueError(f"{segment}: checkpoint mismatch")
        if manifest["config_sha256"] != provenance["config_sha256"]:
            raise ValueError(f"{segment}: config mismatch")
        for name, digest in manifest["calibration"].items():
            if sha(args.openpi_out / "samples" / name) != digest:
                raise ValueError(f"Calibration input changed: {name}")
    for name, info in build["engines"].items():
        if sha(args.artifact_dir / "engines" / name) != info["sha256"]:
            raise ValueError(f"Engine hash mismatch: {name}")
    samples = sorted((args.openpi_out / "samples").glob("sample_*.npz"))
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("max-samples must be positive")
        samples = samples[:args.max_samples]
    if not samples:
        raise ValueError("No input samples")
    out = new_directory(args.out_dir)
    cfg = json.loads((args.openpi_out / "config.json").read_text())
    model, _ = load_pi05_pytorch(checkpoint.parent, args.device, config_name=config_name)
    if not model.pi05:
        raise ValueError("Only pi05 replay is supported")
    samplers = {"bf16": Bf16Fp8ActionSampler(model, args.artifact_dir, args.device)}
    if args.fp16_control:
        samplers["fp16_control"] = Bf16Fp8ActionSampler(
            model, args.artifact_dir, args.device, fp16_control=True)
    calibrated = {digest for m in build["exports"].values() for digest in m["calibration"].values()}
    arrays = {variant: {} for variant in samplers}
    rows = []
    with torch.no_grad():
        for i, path in enumerate(samples):
            obs, noise, ref = load_sample(path, args.device)
            verify_preprocessing(model, obs)
            l0 = model.sample_actions(args.device, obs, noise=noise.clone(), num_steps=cfg["num_steps"])
            l0_error = metrics(ref, l0[0].float().cpu().numpy())
            if l0_error["max_abs"] > 1e-5:
                raise ValueError(f"L0 replay mismatch for {path.name}: {l0_error}")
            row = {"sample": path.name, "sha256": sha(path), "l0_replay": l0_error}
            row["split"] = "calibration" if row["sha256"] in calibrated else "held_out"
            for variant, sampler in samplers.items():
                value = sampler(args.device, obs, noise=noise.clone(), num_steps=cfg["num_steps"])
                value = value[0].float().cpu().numpy()
                arrays[variant][path.stem] = value
                row[variant] = metrics(ref, value)
                row[variant + "_active7"] = metrics(ref[:, :7], value[:, :7])
            rows.append(row)
            print(f"[compare] {i+1}/{len(samples)} {row}", flush=True)
    summary = {v: float(np.mean([r[v]["rmse"] for r in rows])) for v in samplers}
    for variant, values in arrays.items():
        np.savez(out / f"actions_{variant}.npz", **values)
    write_json(out / "comparison.json", {
        **provenance, "build_manifest_sha256": sha(args.artifact_dir / "build_manifest.json"),
        "n_samples": len(rows), "scope": "Prefix+Denoise TRT; shared original PyTorch Vision/action loop",
        "metric": "mean per-sample RMSE over model-space 10x32 actions, FP64 metric arithmetic",
        "mean_rmse": summary, "by_split": grouped_rmse(rows, samplers), "rows": rows,
        "gpu": torch.cuda.get_device_name(args.device), "torch": torch.__version__,
        "caveat": "Matched calibration; compares complete dtype policies, including mask handling and TRT tactics.",
    })
    print(f"[compare] {summary} -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--openpi-out", type=Path, required=True)
    export.add_argument("--scope", choices=("prefix", "denoise"), required=True)
    export.add_argument("--out-dir", type=Path, required=True)
    export.add_argument("--num-calib", type=int, default=16)
    export.add_argument("--config-name", default=DEFAULT_CONFIG)
    export.add_argument("--device", default="cuda:0")
    export.add_argument("--fp16-control", action="store_true")
    build = sub.add_parser("build")
    build.add_argument("--onnx-root", type=Path, required=True)
    build.add_argument("--out-dir", type=Path, required=True)
    build.add_argument("--trt-root", type=Path,
                       default=Path(os.environ.get("TRT_ROOT", "/share_data/bruce/software/TensorRT-11.2.1.2")))
    build.add_argument("--optimization-level", type=int, choices=range(6), default=3)
    build.add_argument("--fp16-control", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("--openpi-out", type=Path, required=True)
    compare.add_argument("--artifact-dir", type=Path, required=True)
    compare.add_argument("--out-dir", type=Path, required=True)
    compare.add_argument("--max-samples", type=int)
    compare.add_argument("--device", default="cuda:0")
    compare.add_argument("--fp16-control", action="store_true")
    args = ap.parse_args()
    {"export": export_command, "build": build_command, "compare": compare_command}[args.command](args)


if __name__ == "__main__":
    main()
