"""CPU checks for dtype boundaries, ONNX audit and overwrite protection."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import torch

from deploy.tensorrt.pipeline.fp8_bf16 import pipeline
from deploy.tensorrt.pipeline.fp8_bf16.pipeline import inspect_onnx, metrics, new_directory, validate_build_contract
from deploy.tensorrt.pipeline.fp8_bf16.sampler import Bf16Fp8ActionSampler


from deploy.tensorrt.runtime.mxfp8_policy import deployment_identity
from deploy.tensorrt.runtime.trt_runner import TensorRTRunner


class EvaluationContractTests(unittest.TestCase):
    def test_mxfp8_builds_match_recipe_stage_and_checkpoint(self):
        digest = hashlib.sha256(b"weights").hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "model.safetensors"
            weights.write_bytes(b"weights")
            recipe = json.dumps({"checkpoint": {"sha256": digest}, "format": "MXFP8_E4M3"}).encode()
            (root / "recipe.json").write_bytes(recipe)
            for stage in ("vision", "prefix", "denoise"):
                (root / stage).mkdir()
                receipt = {"stage": stage, "format": "mxfp8", "recipe_sha256": hashlib.sha256(recipe).hexdigest(),
                           "engine_sha256": hashlib.sha256(stage.encode()).hexdigest()}
                (root / stage / "mxfp8.build.json").write_text(json.dumps(receipt))
            self.assertEqual(deployment_identity(root, root)["checkpoint_sha256"], digest)
            weights.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                deployment_identity(root, root)
            weights.write_bytes(b"weights")
            (root / "prefix/mxfp8.build.json").write_bytes((root / "denoise/mxfp8.build.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "stage"):
                deployment_identity(root, root)

    def test_changed_plan_is_rejected_before_deserialization(self):
        from unittest.mock import MagicMock
        trt = MagicMock()
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", {"tensorrt": trt}), patch(
            "torch.cuda.is_available", return_value=True
        ):
            plan = Path(folder) / "mxfp8.plan"
            plan.write_bytes(b"substituted plan")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                TensorRTRunner(plan, expected_sha256=hashlib.sha256(b"original").hexdigest())
            trt.Runtime.return_value.deserialize_cuda_engine.assert_not_called()

    def test_balanced_calibration_and_separate_rmse(self):
        with tempfile.TemporaryDirectory() as folder:
            for i, suite in enumerate(("a", "a", "b", "b")):
                np.savez(Path(folder) / f"sample_{i}.npz", suite=suite)
            selected = pipeline.calibration_samples(Path(folder), 2)
            self.assertEqual([p.stem for p in selected], ["sample_0", "sample_2"])
        rows = [{"split": "calibration", "bf16": {"rmse": 1.}}, {"split": "held_out", "bf16": {"rmse": 3.}}]
        result = pipeline.grouped_rmse(rows, ["bf16"])
        self.assertEqual(result["held_out"], {"n_samples": 1, "mean_rmse": {"bf16": 3.}})
        self.assertIsNone(pipeline.grouped_rmse(rows[:1], ["bf16"])["held_out"]["mean_rmse"]["bf16"])


class DtypeTests(unittest.TestCase):
    def sampler(self, control=False):
        obj = object.__new__(Bf16Fp8ActionSampler)
        obj.fp16_control = control
        return obj

    def test_bf16_mask_preserves_original_finite_sentinel(self):
        mask = torch.tensor([0.0, -2.3819763e38], dtype=torch.float32)
        actual = self.sampler()._mask(mask)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(actual, mask.bfloat16()))
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLess(actual[1].item(), -1e30)

    def test_fp16_control_keeps_legacy_mask_semantics(self):
        result = self.sampler(True)._mask(torch.tensor([0.0, -2.3819763e38]))
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result.tolist(), [0.0, -10000.0])

    def test_nonfinite_bf16_mask_rejected(self):
        with self.assertRaises(ValueError):
            self.sampler()._mask(torch.tensor([float('-inf')]))

    def test_wrong_engine_dtype_rejected(self):
        runner = SimpleNamespace(
            engine=SimpleNamespace(get_tensor_dtype=lambda name: torch.float16),
            _torch_dtype=lambda dtype: dtype,
            input_names=['inputs_embeds'], output_names=['past_kv'],
        )
        with self.assertRaises(TypeError):
            self.sampler()._validate_io(runner, 'prefix')

    def test_missing_engine_cannot_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                Bf16Fp8ActionSampler(None, directory)

    def test_output_directory_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'new'
            new_directory(path)
            with self.assertRaises(FileExistsError):
                new_directory(path)

    def test_metrics_reject_nonfinite_and_wrong_shape(self):
        for value in (np.array([np.nan]), np.zeros(2)):
            with self.assertRaises(ValueError):
                metrics(np.zeros(1), value)
        self.assertEqual(metrics(np.zeros(2), np.ones(2))['rmse'], 1.0)


class GraphAuditTests(unittest.TestCase):
    def graph(self, dtype=T.BFLOAT16, qdtype=T.FLOAT8E4M3FN, extra_cast=False):
        scale = h.make_tensor('scale', T.FLOAT, [], [1.0])
        zero = h.make_tensor('zero', qdtype, [], [0])
        nodes = [h.make_node('Cast', ['inputs_embeds'], ['f32'], to=T.FLOAT),
                 h.make_node('QuantizeLinear', ['f32', 'scale', 'zero'], ['q']),
                 h.make_node('DequantizeLinear', ['q', 'scale', 'zero'], ['dq']),
                 h.make_node('MatMul', ['dq', 'dq'], ['k'], name='/k_proj/MatMul'),
                 h.make_node('MatMul', ['dq', 'dq'], ['v'], name='/v_proj/MatMul'),
                 h.make_node('Add', ['k', 'v'], ['sum']),
                 h.make_node('Cast', ['sum'], ['past_kv'], to=dtype)]
        if extra_cast:
            nodes.append(h.make_node('Cast', ['dq'], ['unused_fp16'], to=T.FLOAT16))
        return h.make_model(h.make_graph(nodes, 'audit',
            [h.make_tensor_value_info('inputs_embeds', dtype, [1, 1])],
            [h.make_tensor_value_info('past_kv', dtype, [1, 1])], [scale, zero]),
            opset_imports=[h.make_opsetid('', 19)])

    def audit(self, graph, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.onnx'
            onnx.save(graph, path)
            with patch.object(pipeline, "NUM_LAYERS", 1):
                return inspect_onnx(path, **kwargs)

    def test_bf16_fp32_fp8_graph_accepted(self):
        self.assertEqual(self.audit(self.graph(), bf16=True)['quantize_nodes'], 1)

    def test_dead_qdq_and_partial_projection_bypass_rejected(self):
        for bypass in ("output", "weight"):
            graph = self.graph()
            if bypass == "output":
                graph.graph.node[-1].input[0] = "inputs_embeds"
            else:
                graph.graph.node[3].input[1] = "f32"
            with self.subTest(bypass=bypass), self.assertRaises(ValueError):
                self.audit(graph, bf16=True)

    def test_fp16_contamination_rejected(self):
        with self.assertRaises(ValueError):
            self.audit(self.graph(extra_cast=True), bf16=True)

    def test_int8_qdq_cannot_be_mislabeled_fp8(self):
        with self.assertRaises(ValueError):
            self.audit(self.graph(qdtype=T.INT8), bf16=True)

    def test_fp16_control_is_a_separate_contract(self):
        graph = self.graph(dtype=T.FLOAT16)
        self.audit(graph, bf16=False)
        with self.assertRaises(ValueError):
            self.audit(graph, bf16=True)

    def test_nvidia_fp8_qdq_accepted_only_in_trt_domain(self):
        graph = self.graph()
        graph.opset_import.append(h.make_opsetid('trt', 1))
        for node in graph.graph.node:
            if node.op_type in ('QuantizeLinear', 'DequantizeLinear'):
                node.op_type = 'TRT_FP8' + node.op_type
                node.domain = 'trt'
                del node.input[2:]
        self.audit(graph, bf16=True)
        for node in graph.graph.node:
            if node.domain == 'trt':
                node.domain = 'untrusted'
        with self.assertRaises(ValueError):
            self.audit(graph, bf16=True)


class ManifestTests(unittest.TestCase):
    def manifest(self):
        return {'exports': {s: {'config_name': 'pi05_custom'} for s in ('prefix', 'denoise')},
                'engines': {f'{s}_mtqfp8_{v}.plan': {} for s in ('prefix', 'denoise')
                            for v in ('bf16', 'fp16_control')}}

    def test_empty_or_incomplete_engine_manifest_rejected(self):
        for names in ([], ['prefix_mtqfp8_bf16.plan']):
            build = self.manifest()
            build['engines'] = {n: {} for n in names}
            with self.assertRaises(ValueError):
                validate_build_contract(build, fp16_control=False)

    def test_control_requires_both_control_engines(self):
        build = self.manifest()
        del build['engines']['denoise_mtqfp8_fp16_control.plan']
        validate_build_contract(build, fp16_control=False)
        with self.assertRaises(ValueError):
            validate_build_contract(build, fp16_control=True)

    def test_config_is_preserved_and_mismatch_rejected(self):
        build = self.manifest()
        self.assertEqual(validate_build_contract(build, fp16_control=True), 'pi05_custom')
        build['exports']['prefix']['config_name'] = 'pi05_libero'
        with self.assertRaises(ValueError):
            validate_build_contract(build, fp16_control=True)

    def test_trt_root_environment_and_explicit_override(self):
        for extra, expected in (([], '/tmp/env-trt'), (['--trt-root', '/tmp/cli-trt'], '/tmp/cli-trt')):
            argv = ['pipeline.py', 'build', '--onnx-root', '/tmp/onnx', '--out-dir', '/tmp/new', *extra]
            with patch.dict('os.environ', {'TRT_ROOT': '/tmp/env-trt'}), patch('sys.argv', argv), \
                    patch.object(pipeline, 'build_command') as build:
                pipeline.main()
                self.assertEqual(build.call_args.args[0].trt_root, Path(expected))


if __name__ == '__main__':
    unittest.main()
