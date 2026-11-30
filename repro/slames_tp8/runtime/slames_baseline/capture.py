"""Explicitly armed, baseline-only capture; importing this does not load vLLM."""

import os
import re
from pathlib import Path

import torch

from .io import canonical_hash, write_json


def cpu_copy(value):
    """Never retain a borrowed device/CPU view that the model can overwrite."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True).contiguous()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return type(value)(cpu_copy(v) for v in value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"Unsupported replay argument: {type(value)}")


def save_tensors(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def row_map(row_count: int, offset: int, length: int, mask=None, real_rows=None):
    positions = torch.arange(offset, offset + row_count, dtype=torch.int64)
    valid = positions < length
    if real_rows is not None:
        valid &= torch.arange(row_count) < real_rows
    if mask is not None:
        mask = cpu_copy(mask).bool().flatten()
        if mask.numel() != row_count:
            raise ValueError("MC2 mask and route rows disagree")
        # Missing valid rows would silently corrupt token-matched calibration.
        if not torch.equal(mask, valid):
            raise ValueError("MC2 mask disagrees with the logical token mapping")
    positions[~valid] = -1
    return {"positions": positions, "valid": valid, "offset": offset}


def projection_tiles(hidden, positions, project, tile_size=32):
    """Every TP rank must iterate the same padded native LM-head calls."""
    positions = list(positions)
    for start in range(0, len(positions), tile_size):
        selected = positions[start : start + tile_size]
        block = hidden.new_zeros((tile_size, hidden.shape[-1]))
        block[: len(selected)] = hidden[selected]
        logits = project(block)
        if logits is None:  # Native gather-to-leader heads still join each call.
            yield selected, None
            continue
        if logits.shape[0] != tile_size:
            raise ValueError("Native LM head changed the projection tile row count")
        values = logits[: len(selected)].float().log_softmax(dim=-1)
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite full-vocabulary log probabilities")
        yield selected, values


def tiled_kl(base, perturbed, positions, project, tile_size=32):
    """Future global comparisons: full KL(base || perturbation), temperature 1."""
    chunks = []
    # Keep calls sequential: both sides can enter TP collectives.
    for start in range(0, len(positions), tile_size):
        selected = positions[start : start + tile_size]
        _, baseline = next(projection_tiles(base, selected, project, tile_size))
        _, changed = next(projection_tiles(perturbed, selected, project, tile_size))
        if baseline is None or changed is None:
            continue
        kl = (baseline.exp() * (baseline - changed)).sum(dim=-1)
        if not torch.isfinite(kl).all():
            raise ValueError("Non-finite KL")
        chunks.append(cpu_copy(kl))
    return torch.cat(chunks) if chunks else None


class BaselineCollector:
    """Single fresh full-prefill request, 40 MoEs; no pruning or replay here.

    Layer activations are spooled to disk to bound host memory. Replicated MoE
    inputs/outputs are written by TP rank 0; SP activations and routes remain
    sharded. All files carry logical positions, including explicit invalid rows.
    """

    def __init__(self, output, rank, tp_size, layers=40, top_k=6, experts=384):
        self.output = Path(output)
        self.rank, self.tp_size = rank, tp_size
        if not 0 <= rank < tp_size:
            raise ValueError("Invalid TP rank")
        self.layers, self.top_k, self.experts = layers, top_k, experts
        self.sample = None
        self.active = False
        self.real_execution = False
        self.pending = {}
        self.completed = set()
        self.phase = "idle"

    def arm(self, sample):
        if self.phase not in {"idle", "complete"}:
            raise RuntimeError(f"Cannot arm collector in state {self.phase}")
        sample_id = sample["sample_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sample_id):
            raise ValueError("Unsafe sample ID")
        ids = sample["full_token_ids"]
        p, n = sample["prompt_len"], len(ids)
        if not 0 < p < n <= 2048:
            raise ValueError("Need a complete prompt+answer sequence <=2048 tokens")
        expected = list(range(p - 1, n - 1))
        if sample["answer_prediction_positions"] != expected:
            raise ValueError("Incorrect next-token answer prediction alignment")
        self.directory = self.output / sample_id / f"tp_{self.rank:02d}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.sample = dict(sample)
        self.completed.clear()
        self.pending.clear()
        self.phase = "armed"
        write_json(self.directory / "status.json", self.status())
        return self.status()

    def execution_start(self, real):
        self.real_execution = bool(real)
        if not real:
            self.active = False

    def begin_batch(self, batch):
        if not self.real_execution or self.phase != "armed":
            return
        n = len(self.sample["full_token_ids"])
        if batch.num_reqs != 1 or batch.num_tokens != n:
            raise ValueError("Capture requires one unchunked fresh QA per request")
        if getattr(batch, "num_draft_tokens", 0):
            raise ValueError("Speculation must be disabled during calibration")
        ids = cpu_copy(batch.input_ids).flatten()
        positions = cpu_copy(batch.positions).flatten()
        padding = cpu_copy(batch.is_padding).bool().flatten()
        if ids[:n].tolist() != self.sample["full_token_ids"]:
            raise ValueError("Runtime tokens differ from the frozen dataset")
        if positions[:n].tolist() != list(range(n)):
            raise ValueError("Partial/reused prefill state is unsupported")
        if padding[:n].any() or not padding[n:].all():
            raise ValueError("Unexpected prefill padding layout")
        self.batch_rows = len(positions)
        self.active, self.phase = True, "capturing"
        save_tensors(
            self.directory / "tokens.pt",
            {
                "input_ids": ids,
                "positions": positions,
                "is_padding": padding,
                "answer_prediction_positions": torch.tensor(
                    self.sample["answer_prediction_positions"], dtype=torch.int64
                ),
                "prompt_prediction_positions": torch.tensor(
                    self.sample["prompt_prediction_positions"], dtype=torch.int64
                ),
            },
        )

    def moe_enter(self, layer, hidden, arguments):
        if not self.active:
            return
        if layer in self.pending or layer in self.completed:
            raise RuntimeError(f"MoE layer {layer} executed twice")
        if not 0 <= layer < self.layers:
            raise ValueError("Unexpected layer")
        sharded = bool(arguments.get("already_sequence_parallel", False))
        expected_rows = (
            (self.batch_rows + self.tp_size - 1) // self.tp_size
            if sharded
            else self.batch_rows
        )
        if hidden.shape[0] != expected_rows:
            raise ValueError("MoE input shape disagrees with SP layout")
        offset = self.rank * expected_rows if sharded else 0
        keep_activation = sharded or self.rank == 0
        copied_hidden = cpu_copy(hidden) if keep_activation else None
        if copied_hidden is not None:
            mapping = row_map(
                hidden.shape[0], offset, len(self.sample["full_token_ids"])
            )
            if not torch.isfinite(copied_hidden[mapping["valid"]]).all():
                raise ValueError("Non-finite baseline MoE input")
        self.pending[layer] = {
            "layer": layer,
            "tp_rank": self.rank,
            "tp_size": self.tp_size,
            "moe_layout": "sequence_shard" if sharded else "replicated",
            "activation_owner": keep_activation,
            "mapping": row_map(
                hidden.shape[0], offset, len(self.sample["full_token_ids"])
            ),
            "x": copied_hidden,
            "call_arguments": cpu_copy(arguments) if keep_activation else None,
        }

    def routes(self, layer, weights, ids, mask, offset, real_rows):
        if not self.active:
            return
        record = self.pending[layer]
        if "routes" in record:
            raise RuntimeError("Router observer ran twice")
        if ids.ndim != 2 or ids.shape != weights.shape or ids.shape[1] != self.top_k:
            raise ValueError("Expected the original Top-6 routing slots")
        mapping = row_map(
            ids.shape[0], offset, len(self.sample["full_token_ids"]), mask, real_rows
        )
        original_dtype = str(weights.dtype)
        weights = cpu_copy(weights).float()
        ids = cpu_copy(ids).to(torch.int32)
        valid = mapping["valid"]
        if not torch.isfinite(weights[valid]).all() or (weights[valid] < 0).any():
            raise ValueError("Invalid native routing weights")
        zero_mass = valid & (weights.sum(dim=-1) <= 0)
        if zero_mass.any():
            save_tensors(
                self.directory / f"route_anomaly_layer_{layer:02d}.pt",
                {
                    "layer": layer,
                    "mapping": mapping,
                    "weights_fp32": weights,
                    "ids": ids,
                    "zero_mass_positions": mapping["positions"][zero_mass],
                    "baseline_input": record["x"],
                    "call_arguments": record["call_arguments"],
                },
            )
            if not getattr(self, "diagnostic_allow_zero_mass", False):
                raise ValueError("Zero routing mass on a valid token")
        if ((ids[valid] < 0) | (ids[valid] >= self.experts)).any():
            raise ValueError("Baseline contains non-native routed expert IDs")
        record["routes"] = {
            "ids": ids,
            "weights_fp32": weights,
            "original_weight_dtype": original_dtype,
            "mapping": mapping,
            "slot_order": "native; unsorted",
            "normalization": "native; not renormalized by collector",
        }

    def moe_exit(self, layer, output):
        if not self.active:
            return
        record = self.pending.pop(layer)
        if "routes" not in record:
            raise RuntimeError(f"Missing native routes for layer {layer}")
        if output.shape[0] != len(record["mapping"]["positions"]):
            raise ValueError("MoE output layout changed")
        record["y"] = cpu_copy(output) if record["activation_owner"] else None
        if record["y"] is not None:
            if not torch.isfinite(record["y"][record["mapping"]["valid"]]).all():
                raise ValueError("Non-finite baseline MoE output")
        record["output_boundary"] = "shared+routed; before residual/HyperConnection"
        save_tensors(self.directory / f"layer_{layer:02d}.pt", record)
        self.completed.add(layer)

    def finish(self, hidden, project=None):
        if not self.active:
            return
        if self.completed != set(range(self.layers)) or self.pending:
            raise RuntimeError("Incomplete MoE capture; refusing completion marker")
        n = len(self.sample["full_token_ids"])
        if hidden.ndim != 2 or hidden.shape[0] < n:
            raise ValueError("Final normalized representation is incomplete")
        if self.rank == 0:
            final_hidden = cpu_copy(hidden[:n])
            if not torch.isfinite(final_hidden).all():
                raise ValueError("Non-finite final normalized representation")
            save_tensors(
                self.directory / "final_hidden.pt",
                {
                    "hidden": final_hidden,
                    "positions": torch.arange(n),
                    "boundary": "model output after final norm; before native LM head",
                },
            )
        if project is not None:
            self.save_projection_summary(hidden, project)
        self.active, self.real_execution = False, False
        self.phase = "complete"
        write_json(self.directory / "status.json", self.status())

    def save_projection_summary(self, hidden, project):
        # Prompt and Answer are both checked, with EOS included in the latter.
        positions, target_logp, entropies = [], [], []
        for selected, logp in projection_tiles(
            hidden, list(range(len(self.sample["full_token_ids"]) - 1)), project
        ):
            if logp is None:
                continue
            labels = torch.tensor(
                [self.sample["full_token_ids"][p + 1] for p in selected],
                dtype=torch.int64,
                device=logp.device,
            )
            positions.extend(selected)
            target_logp.append(cpu_copy(logp.gather(1, labels[:, None]).flatten()))
            entropies.append(cpu_copy(-(logp.exp() * logp).sum(dim=-1)))
        if positions:
            save_tensors(
                self.directory / "distribution_summary.pt",
                {
                    "positions": torch.tensor(positions),
                    "target_log_probability": torch.cat(target_logp),
                    "entropy": torch.cat(entropies),
                    "temperature": 1.0,
                    "vocabulary": "complete native LM head; no sampling filters",
                },
            )

    def fail(self, reason):
        if self.sample is None:
            return
        self.active, self.real_execution, self.phase = False, False, "failed"
        self.pending.clear()
        write_json(self.directory / "status.json", {**self.status(), "error": reason})

    def status(self):
        return {
            "schema_version": 1,
            "phase": self.phase,
            "sample_id": self.sample["sample_id"] if self.sample else None,
            "sample_token_hash": (
                canonical_hash(self.sample["full_token_ids"]) if self.sample else None
            ),
            "tp_rank": self.rank,
            "tp_size": self.tp_size,
            "completed_layers": sorted(self.completed),
            "expected_layers": self.layers,
            "route_policy": "baseline; no experts skipped",
            "final_hidden_owner": 0,
        }
