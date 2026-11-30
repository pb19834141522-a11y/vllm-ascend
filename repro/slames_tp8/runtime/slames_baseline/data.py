"""Prepare disjoint GSM8K splits without importing Torch or loading model weights."""

import argparse
import importlib.util
import json
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .io import canonical_hash, read_jsonl, sha256_file, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/tmp/p00948912-dsv41-1017-runtime-20261021T081310Z")
SOURCE = Path(
    "/home/p00948912/vllm_profile/"
    "dsv41_v2_gsm8k_remaining919_0shot_pair_20261023_061620/"
    "dataset/gsm8k/train.jsonl"
)
PROMPT = (
    "Answer the following question.The last line of the response should follow "
    'this format: "answer:$ANSWER" (without quotes), where ANSWER is a number. '
    "Let's think step by step.\n\nQuestion: {question}"
)


def normalized_question(question: str) -> str:
    return " ".join(question.split()).casefold()


def normalize_answer(answer: str) -> tuple[str, str]:
    rationale, separator, numeric = answer.rpartition("####")
    if not separator:
        raise ValueError("Reference is missing the final #### numeric label")
    numeric = numeric.strip().replace(",", "")
    try:
        value = Decimal(numeric)
    except InvalidOperation as error:
        raise ValueError("Reference numeric label is not a decimal number") from error
    if not value.is_finite():
        raise ValueError("Reference numeric label must be finite")
    rationale = re.sub(r"<<[^<>]*>>", "", rationale).strip()
    if "<<" in rationale or ">>" in rationale:
        raise ValueError("Malformed calculator annotation")
    return f"{rationale}\nanswer:{numeric}", numeric


class NativeChatTokenizer:
    """Use the frozen V4.1 formatter plus its original tokenizer.json on CPU."""

    def __init__(self, model: Path = MODEL, source_root: Path = ROOT / "src"):
        from tokenizers import Tokenizer

        self.model = Path(model)
        self.formatter_path = source_root / "vllm/tokenizers/deepseek_v41_encoding.py"
        spec = importlib.util.spec_from_file_location(
            "slames_frozen_v41_formatter", self.formatter_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load the frozen V4.1 formatter")
        formatter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(formatter)
        self.encode_messages = formatter.encode_messages
        self.tokenizer = Tokenizer.from_file(str(self.model / "tokenizer.json"))
        config = json.loads((self.model / "config.json").read_text())
        self.eos_token_id = config["eos_token_id"]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prepare(self, row: dict, source_row: int) -> dict:
        question = row["question"].strip()
        reference, numeric = normalize_answer(row["answer"])
        user_message = {"role": "user", "content": PROMPT.format(question=question)}
        messages = [user_message]
        prefix_text = self.encode_messages(messages, thinking_mode="chat")
        full_text = self.encode_messages(
            messages + [{"role": "assistant", "content": reference}],
            thinking_mode="chat",
        )
        if not full_text.startswith(prefix_text):
            raise ValueError("Generation prefix is not a text prefix of full input")
        prefix_ids = self.encode(prefix_text)
        full_ids = self.encode(full_text)
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError("Generation prefix is not a token prefix of full input")
        if not prefix_ids or len(full_ids) <= len(prefix_ids):
            raise ValueError("Empty question or reference token span")
        if full_ids[-1] != self.eos_token_id:
            raise ValueError("Teacher-forcing sequence does not end in model EOS")
        prompt_len, total = len(prefix_ids), len(full_ids)
        return {
            "sample_id": f"gsm8k_train_{source_row:05d}",
            "source_row": source_row,
            "source_question": row["question"],
            "source_answer": row["answer"],
            "question": question,
            "question_hash": canonical_hash(normalized_question(question)),
            "reference_answer": reference,
            "reference_numeric": numeric,
            "messages": messages,
            "reasoning_effort": "none",
            "prompt_text": prefix_text,
            "full_text": full_text,
            "prompt_token_ids": prefix_ids,
            "full_token_ids": full_ids,
            "prompt_len": prompt_len,
            "num_tokens": total,
            "answer_input_positions": list(range(prompt_len, total)),
            "answer_prediction_positions": list(range(prompt_len - 1, total - 1)),
            "prompt_prediction_positions": list(range(prompt_len - 1)),
            "valid_positions": list(range(total)),
            "eos_token_id": self.eos_token_id,
            "prompt_ids_sha256": canonical_hash(prefix_ids),
            "full_ids_sha256": canonical_hash(full_ids),
        }


def prepare_dataset(
    tokenizer,
    source: Path,
    output: Path,
    seed: int = 0,
    calibration: int = 100,
    validation: int = 100,
    warmup: int = 8,
    max_tokens: int = 2048,
) -> dict:
    if min(calibration, validation, warmup, max_tokens) <= 0:
        raise ValueError("Split sizes and token limit must be positive")
    if (output / "manifest.json").exists():
        raise FileExistsError(
            "Prepared data already exists; do not overwrite frozen splits"
        )
    rows = read_jsonl(source)
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    selected, rejected, seen = [], [], set()
    required = calibration + validation + warmup
    for index in indices:
        try:
            row = rows[index]
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError("Missing nonempty question")
            if not isinstance(row.get("answer"), str):
                raise ValueError("Missing answer")
            digest = canonical_hash(normalized_question(row["question"]))
            if digest in seen:
                raise ValueError("Duplicate normalized question")
            prepared = tokenizer.prepare(row, index)
            if prepared["num_tokens"] > max_tokens:
                raise ValueError(f"Sequence exceeds {max_tokens} tokens")
            seen.add(digest)
            selected.append(prepared)
        except (KeyError, ValueError, InvalidOperation) as error:
            rejected.append({"source_row": index, "reason": str(error)})
        if len(selected) == required:
            break
    if len(selected) != required:
        raise ValueError(f"Only {len(selected)} valid samples; need {required}")
    splits = {
        "calibration": selected[:calibration],
        "validation": selected[calibration : calibration + validation],
        "warmup": selected[calibration + validation :],
    }
    files = {}
    for split, records in splits.items():
        for record in records:
            record["split"] = split
        path = output / f"{split}.jsonl"
        write_jsonl(path, records)
        files[split] = {"path": str(path), "sha256": sha256_file(path)}
    write_jsonl(output / "rejected.jsonl", rejected)
    lengths = {
        split: {
            "samples": len(records),
            "prompt_tokens": sum(r["prompt_len"] for r in records),
            "answer_tokens_including_eos": sum(
                r["num_tokens"] - r["prompt_len"] for r in records
            ),
            "max_sequence_tokens": max(r["num_tokens"] for r in records),
            "min_sequence_tokens": min(r["num_tokens"] for r in records),
        }
        for split, records in splits.items()
    }
    manifest = {
        "schema_version": 1,
        "source": str(source),
        "source_sha256": sha256_file(source),
        "source_rows": len(rows),
        "seed": seed,
        "max_tokens": max_tokens,
        "truncation": False,
        "reasoning_effort": "none",
        "prompt_template": PROMPT,
        "normalization": "remove calculator annotations; #### -> answer:",
        "rejected_before_selection_completed": len(rejected),
        "files": files,
        "lengths": lengths,
        "smoke_sample_ids": [r["sample_id"] for r in splits["calibration"][:8]],
        "question_overlap": False,
    }
    if isinstance(tokenizer, NativeChatTokenizer):
        manifest["tokenizer_sha256"] = sha256_file(tokenizer.model / "tokenizer.json")
        manifest["formatter_sha256"] = sha256_file(tokenizer.formatter_path)
        manifest["model_config_sha256"] = sha256_file(tokenizer.model / "config.json")
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    manifest = prepare_dataset(
        NativeChatTokenizer(args.model), args.source, args.output
    )
    print(json.dumps(manifest["lengths"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
