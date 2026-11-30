"""Check native baseline repeats before attributing differences to graph switches."""

import json

from .io import canonical_hash, write_json


def run(llm, output, samples, label="native_repeats", deterministic=False):
    from vllm import SamplingParams

    if deterministic:
        flags = llm.collective_rpc("slames_diagnostic_determinism", args=(True, False))
        write_json(output / f"diagnostics/{label}_flags.json", flags)
    manifest = json.loads((output / "sample_manifest.json").read_text())
    prompts = [
        {"prompt_token_ids": llm.get_tokenizer().encode(row["prompt"])}
        for row in manifest[:2]
    ]
    results = []
    for repeat in range(4):
        outputs = llm.generate(
            prompts,
            SamplingParams(
                temperature=0,
                seed=42,
                max_tokens=32,
                min_tokens=32,
                ignore_eos=True,
                logprobs=5,
            ),
            use_tqdm=False,
        )
        rows = []
        for index, row in enumerate(outputs):
            completion = row.outputs[0]
            rows.append(
                {
                    "prompt_index": index,
                    "prompt_matches": row.prompt_token_ids
                    == prompts[index]["prompt_token_ids"],
                    "ids": list(completion.token_ids),
                    "text": completion.text,
                    "logprobs": [
                        {str(k): float(v.logprob) for k, v in step.items()}
                        for step in completion.logprobs
                    ],
                }
            )
        results.append(
            {"repeat": repeat, "prompt_hash": canonical_hash(prompts), "rows": rows}
        )
        write_json(output / f"diagnostics/{label}.json", results)
    return {"repeats": len(results), "path": str(output / f"diagnostics/{label}.json")}
