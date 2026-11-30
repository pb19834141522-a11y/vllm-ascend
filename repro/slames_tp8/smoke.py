"""Compare deterministic short Baseline requests between static layouts."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen


PROMPTS = (
    "What is 2 plus 3? Answer with the number only.",
    "The capital of France is",
    "Complete the sequence: 1, 2, 3, 4,",
    "请用一句话解释为什么天空看起来是蓝色的。",
)


def query(port, prompt, tokens, *, numeric=False):
    body = {
        "model": "dsv41-tp8-tiles", "prompt": prompt,
        "max_tokens": tokens, "temperature": 0, "seed": 42, "ignore_eos": True,
    }
    if numeric:
        body.update(logprobs=20, return_token_ids=True, return_tokens_as_token_ids=True)
        if isinstance(prompt, list):
            body["add_special_tokens"] = False
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        data = json.load(response)
    if data["usage"]["completion_tokens"] != tokens:
        raise RuntimeError(f"Smoke request did not generate {tokens} tokens")
    choice = data["choices"][0]
    if numeric:
        return {
            "text": choice["text"], "tokens": choice["token_ids"],
            "prompt_tokens": choice["prompt_token_ids"],
            "top_logprobs": choice["logprobs"]["top_logprobs"],
        }
    return {"text": choice["text"]}


def forced_scores(port, expected):
    """Evaluate the same identity continuations under all layouts."""
    prefix = expected["prompt_tokens"]
    output = []
    for token in expected["tokens"]:
        row = query(port, prefix, 1, numeric=True)
        if row["prompt_tokens"] != prefix:
            raise RuntimeError("The service did not score the supplied token prefix exactly")
        output.append({"top_token": row["tokens"][0], "scores": row["top_logprobs"][0]})
        prefix = [*prefix, token]
    return output


def compare_scores(reference, actual):
    """Gate on common-prefix probabilities and allow only small top-token ties."""
    maximum_flip_gap = .15
    maximum_p90_delta = .20
    differences = []
    switches = []
    for prev, curr in zip(reference, actual, strict=True):
        for index, (a, b) in enumerate(zip(prev["fixed_prefix"], curr["fixed_prefix"], strict=True)):
            token_a, token_b = a["top_token"], b["top_token"]
            key_a, key_b = f"token_id:{token_a}", f"token_id:{token_b}"
            common = a["scores"].keys() & b["scores"].keys()
            if not common or {key_a, key_b} - common:
                raise RuntimeError(f"Noncomparable top-token scores at prefix {index}")
            for key in common:
                if a["scores"][key] is None or b["scores"][key] is None:
                    continue
                differences.append(abs(a["scores"][key] - b["scores"][key]))
            if token_a != token_b:
                previous_gap = a["scores"][key_a] - a["scores"][key_b]
                current_gap = b["scores"][key_b] - b["scores"][key_a]
                switches.append((index, token_a, token_b, previous_gap, current_gap))
    if not differences:
        raise RuntimeError("Missing numeric smoke scores")
    p90 = sorted(differences)[int(.9 * (len(differences) - 1))]
    return {
        "compared_logprobs": len(differences),
        "median_abs_delta": median(differences), "p90_abs_delta": p90,
        "switches": switches,
        "valid": p90 <= maximum_p90_delta and all(max(row[-2:]) <= maximum_flip_gap for row in switches),
        "max_allowed_switch_gap": maximum_flip_gap, "max_allowed_p90_abs_delta": maximum_p90_delta,
    }


def rpc(port, method, *args):
    request = Request(
        f"http://127.0.0.1:{port}/collective_rpc",
        data=json.dumps({"method": method, "args": list(args), "timeout": 120}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=140) as response:
        results = json.load(response)["results"]
    if len(results) != 8:
        raise RuntimeError(f"{method} did not reach all eight workers")
    return results


@contextmanager
def diagnostic_flags(port, enable):
    if not enable:
        yield
        return
    status = rpc(port, "slames_restored_control", '{"action":"inspect"}')
    original = {row["deterministic_algorithms"] for row in status}
    overlap = {enabled for row in status for enabled in row["attention_overlap"]}
    if len(original) != 1 or len(overlap) != 1:
        raise RuntimeError("Workers' diagnostic flags were not uniform")
    try:
        rpc(port, "slames_diagnostic_determinism", True, False)
        yield
    finally:
        rpc(port, "slames_diagnostic_determinism", original.pop(), overlap.pop())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--numeric", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    results = []
    with diagnostic_flags(args.port, args.deterministic):
        for index, prompt in enumerate(PROMPTS):
            result = {"prompt": prompt, **query(args.port, prompt, 12, numeric=args.numeric)}
            if args.numeric:
                expected = reference[index] if reference else result
                result["fixed_prefix"] = forced_scores(args.port, expected)
            results.append(result)
    with args.output.open("x") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    if reference is not None and args.numeric:
        comparison = compare_scores(reference, results)
        args.output.with_suffix(".comparison.json").write_text(json.dumps(comparison, indent=2))
        if not comparison["valid"]:
            raise SystemExit("Fixed-prefix scores exceed the numerical smoke tolerance")
    elif reference is not None and reference != results:
        raise SystemExit("Fixed prompt smoke results differ from identity; inspect both outputs before timing")


if __name__ == "__main__":
    main()
