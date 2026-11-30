"""Small repeatability controls; never produce sensitivity or performance data."""

import shutil
from pathlib import Path

from .io import write_json


def factorize_execution(llm, output, sample):
    from vllm import SamplingParams

    output = Path(output)
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
    results = []
    # Communication remains strict throughout this process. Only these two
    # worker-local settings change; compare repeats within each setting.
    for deterministic, overlap in [
        (True, False),
        (True, True),
        (False, True),
        (False, False),
    ]:
        label = f"deterministic_{int(deterministic)}_overlap_{int(overlap)}"
        case = output / label
        states = llm.collective_rpc(
            "slames_diagnostic_determinism", args=(deterministic, overlap)
        )
        write_json(case / "execution_mode.json", states)
        comparisons = []
        for repeat in range(3):
            reference = case / f"reference_{repeat}"
            llm.collective_rpc("slames_reference_arm", args=(str(reference), sample))
            llm.generate(
                [{"prompt_token_ids": sample["full_token_ids"]}],
                sampling,
                use_tqdm=False,
            )
            states = llm.collective_rpc("slames_reference_disable")
            write_json(reference / "states.json", states)
            if any(state.get("finite") is False for state in states):
                raise RuntimeError(f"Non-finite valid rows in {label}, repeat {repeat}")
            if repeat:
                pair = case / f"pair_{repeat}"
                destination = pair / sample["sample_id"] / "tp_00/final_hidden.pt"
                destination.parent.mkdir(parents=True)
                shutil.copyfile(
                    reference / sample["sample_id"] / "final_hidden.pt", destination
                )
                compared = llm.collective_rpc(
                    "slames_reference_compare",
                    args=(str(case / "reference_0"), str(pair), sample),
                )
                comparisons.append(compared[0])
        results.append({"case": label, "comparisons": comparisons})
        print(results[-1], flush=True)
        write_json(
            output / "results.json",
            {
                "communication": "Observed flags are in each execution_mode.json",
                "results": results,
                "scope": "one QA, repeatability only; no quality/speed conclusion",
            },
        )
    llm.collective_rpc("slames_diagnostic_determinism", args=(True, False))
    anchor = output / "deterministic_1_overlap_0/reference_0"
    cross_modes = []
    for result in results[1:]:
        case = output / result["case"]
        pair = case / "against_stable_mode"
        destination = pair / sample["sample_id"] / "tp_00/final_hidden.pt"
        destination.parent.mkdir(parents=True)
        shutil.copyfile(
            case / "reference_0" / sample["sample_id"] / "final_hidden.pt", destination
        )
        compared = llm.collective_rpc(
            "slames_reference_compare", args=(str(anchor), str(pair), sample)
        )
        cross_modes.append({"case": result["case"], **compared[0]})
    write_json(output / "cross_modes.json", cross_modes)
    return results
