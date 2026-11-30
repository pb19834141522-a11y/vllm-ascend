"""Independent expert-skip configuration and frozen artifact validation."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .data import ROOT
from .io import sha256_file
from .model_verification import check_verified_weights


@dataclass(frozen=True)
class SlamesConfig:
    enabled: bool = False
    phase: str = "both"
    thresholds_path: str | None = None
    implementation: str = "fused"
    diagnostics: bool = False

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict):
            raise ValueError("slames_config must be a dictionary")
        if set(value) - {
            "enabled",
            "phase",
            "thresholds_path",
            "implementation",
            "diagnostics",
        }:
            raise ValueError("Unknown slames_config setting")
        config = cls(**value)
        if type(config.enabled) is not bool:
            raise ValueError("slames_config.enabled must be boolean")
        if type(config.diagnostics) is not bool:
            raise ValueError("slames_config.diagnostics must be boolean")
        if config.implementation not in ("fused", "reference"):
            raise ValueError("slames_config.implementation must be fused or reference")
        if config.phase not in ("prefill", "decode", "both"):
            raise ValueError("slames_config.phase must be prefill, decode, or both")
        if config.enabled and not isinstance(config.thresholds_path, str):
            raise ValueError("Enabled expert skipping requires thresholds_path")
        return config

    def load_artifact(self, model_config):
        artifact = json.loads(Path(self.thresholds_path).read_text())
        if (
            artifact.get("schema_version") != 1
            or artifact.get("layers") != list(range(40))
            or artifact.get("num_experts") != 384
            or artifact.get("top_k") != 6
        ):
            raise ValueError("Threshold artifact topology or schema mismatch")
        for key, upper in (("thresholds", 1.01), ("layer_means", 1)):
            values = artifact.get(key)
            if not isinstance(values, list) or len(values) != 40:
                raise ValueError(f"Expected forty {key}")
            if any(
                isinstance(v, bool)
                or not isinstance(v, int | float)
                or not math.isfinite(v)
                or not 0 <= v <= upper
                for v in values
            ):
                raise ValueError(f"Invalid {key}")
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        if artifact["model"] != manifest:
            raise ValueError("Model/tokenizer/data manifest mismatch")
        inputs = os.environ.get("SLAMES_REPRO_INPUTS")
        data_directory = Path(inputs) if inputs else ROOT / "data"
        if artifact["calibration_data_sha256"] != sha256_file(
            data_directory / "calibration.jsonl"
        ):
            raise ValueError("Calibration data changed after threshold freezing")
        if artifact["model_weight_inventory_sha256"] != sha256_file(
            ROOT / "provenance/weight_inventory.json"
        ):
            raise ValueError("Weight manifest changed after threshold freezing")
        model = Path(model_config.model)
        tokenizer = Path(model_config.tokenizer)
        if sha256_file(model / "config.json") != manifest["model_config_sha256"]:
            raise ValueError("Actual model configuration does not match calibration")
        if sha256_file(tokenizer / "tokenizer.json") != manifest["tokenizer_sha256"]:
            raise ValueError("Actual tokenizer does not match calibration")
        weights = json.loads((ROOT / "provenance/weight_inventory.json").read_text())
        if (
            sha256_file(model / "model.safetensors.index.json")
            != weights["index_sha256"]
        ):
            raise ValueError("Actual model weight index does not match calibration")
        if inputs:
            check_verified_weights(model, Path(inputs), weights["referenced_files"])
            return artifact
        for name, expected in weights["referenced_files"].items():
            path = model / name
            stat = path.stat()
            if (
                str(path.resolve()) != expected["resolved"]
                or stat.st_size != expected["bytes"]
                or stat.st_mtime_ns != expected["mtime_ns"]
            ):
                raise ValueError(f"Model weight file changed: {name}")
        return artifact
