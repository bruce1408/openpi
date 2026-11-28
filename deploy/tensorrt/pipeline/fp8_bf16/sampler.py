"""Independent BF16/FP32 + FP8 sampler; the existing FP16 sampler is unchanged."""

from pathlib import Path

import torch

from deploy.tensorrt.common import kv_tensor_to_cache
from deploy.tensorrt.runtime.fp8_policy import Fp8ActionSampler, _engine_attention_mask
from deploy.tensorrt.runtime.trt_runner import TensorRTRunner


class Bf16Fp8ActionSampler(Fp8ActionSampler):
    """Run both transformer engines, keeping Vision and the action loop in PyTorch.

    A missing engine is an error. No environment variables or implicit fallback
    select this path. ``fp16_control`` loads separately built matched controls.
    """

    def __init__(self, model, artifact_dir, device="cuda:0", *, fp16_control=False):
        self.model = model
        self.device = device
        self.vision = None  # Intentional, shared original Vision in both arms.
        self.precision = "mtqfp8_fp16_control" if fp16_control else "mtqfp8_bf16"
        self.fp16_control = fp16_control
        engine_dir = Path(artifact_dir) / "engines"
        paths = {s: engine_dir / f"{s}_{self.precision}.plan" for s in ("prefix", "denoise")}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Required engine missing (no fallback): {path}")
        for segment, path in paths.items():
            runner = TensorRTRunner(path, device)
            self._validate_io(runner, segment)
            setattr(self, segment, runner)

    def _validate_io(self, runner, segment):
        expected = torch.float16 if self.fp16_control else torch.bfloat16
        names = ["inputs_embeds", "past_kv"] if segment == "prefix" else ["suffix_embs", "past_kv"]
        for name in names:
            actual = runner._torch_dtype(runner.engine.get_tensor_dtype(name))
            if actual != expected:
                raise TypeError(f"{segment}.{name}: expected {expected}, got {actual}")
        for name in runner.input_names + runner.output_names:
            dtype = runner._torch_dtype(runner.engine.get_tensor_dtype(name))
            if dtype not in (expected, torch.float32, torch.int32, torch.int64, torch.bool):
                raise TypeError(f"Unexpected engine I/O dtype: {segment}.{name}: {dtype}")

    def _mask(self, mask):
        if self.fp16_control:
            return _engine_attention_mask(mask)
        # Preserve the original finite additive mask, including fully masked rows.
        if not torch.isfinite(mask).all():
            raise ValueError("BF16 path requires the original finite additive attention mask")
        return mask.to(torch.bfloat16)

    def _prefix_kv(self, prefix_embs, prefix_mask_4d, prefix_pos):
        out = self.prefix({"inputs_embeds": prefix_embs,
                           "attention_mask": self._mask(prefix_mask_4d),
                           "position_ids": prefix_pos.int()})["past_kv"]
        dtype = self.model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        return kv_tensor_to_cache(out, dtype=dtype), out

    def _denoise_hidden(self, suffix_embs, full_mask_4d, position_ids,
                        adarms_cond, past_cache, past_kv_tensor):
        return self.denoise({"suffix_embs": suffix_embs,
                             "attention_mask": self._mask(full_mask_4d),
                             "position_ids": position_ids.int(),
                             "adarms_cond": adarms_cond,
                             "past_kv": past_kv_tensor})["suffix_hidden"]
