"""π0.5 MXFP8 TensorRT policy for the three separately compiled segments."""

import hashlib
import json
import re
from pathlib import Path

from deploy.tensorrt.pipeline.fp8_bf16.sampler import Bf16Fp8ActionSampler
from deploy.tensorrt.runtime.trt_runner import TensorRTRunner


def deployment_identity(artifacts, checkpoint_dir=None):
    root = Path(artifacts)
    recipe_bytes = (root / "recipe.json").read_bytes()
    recipe = json.loads(recipe_bytes)
    checkpoint_sha = recipe["checkpoint"]["sha256"]
    if recipe["format"] != "MXFP8_E4M3":
        raise ValueError("Expected an MXFP8_E4M3 recipe")
    if checkpoint_dir is not None:
        with (Path(checkpoint_dir) / "model.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checkpoint_sha:
                raise ValueError("Checkpoint does not match MXFP8 recipe")
    recipe_sha = hashlib.sha256(recipe_bytes).hexdigest()
    engines = {}
    for stage in ("vision", "prefix", "denoise"):
        path = root / stage / "mxfp8.build.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Rebuild this stage with the MXFP8 exporter.")
        manifest = json.loads(path.read_bytes())
        if (manifest.get("recipe_sha256"), manifest.get("stage"), manifest.get("format")) != (recipe_sha, stage, "mxfp8"):
            raise ValueError(f"Build manifest does not match recipe and stage: {path}")
        digest = manifest.get("engine_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Missing or invalid engine digest: {path}")
        engines[stage] = digest
    return {"checkpoint_sha256": checkpoint_sha, "recipe_sha256": recipe_sha, "engines": engines}


class MXFP8ActionSampler(Bf16Fp8ActionSampler):
    def __init__(self, model, artifacts, device="cuda:0", *, checkpoint_dir=None):
        self.model = model
        self.device = device
        self.fp16_control = False
        self.precision = "mxfp8"
        self.identity = deployment_identity(artifacts, checkpoint_dir)
        for name, digest in self.identity["engines"].items():
            runner = TensorRTRunner(Path(artifacts) / name / "mxfp8.plan", device, expected_sha256=digest)
            if name != "vision":
                self._validate_io(runner, name)
            setattr(self, name, runner)
