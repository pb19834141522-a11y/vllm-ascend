"""Run the existing vLLM benchmark with client-only SSE token accounting.

No installed package or inference implementation is modified. Request actual
token IDs and attach token counts/timestamps to the saved detailed result.
"""
import inspect
import hashlib
import json
import sys
from pathlib import Path

from vllm.benchmarks.lib import endpoint_request_func as endpoint


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def install_collection():
    source = inspect.getsource(endpoint.async_request_openai_completions)
    source = replace_once(source, "    headers = _get_headers()", '    payload["return_token_ids"] = True\n\n    headers = _get_headers()')
    source = replace_once(source, '    generated_text = ""', '    generated_text = ""\n    token_times = []\n    token_counts = []')
    source = replace_once(source, "                                timestamp = time.perf_counter()",
                          "                                timestamp = time.perf_counter()\n"
                          '                                ids = choices[0].get("token_ids")\n'
                          '                                if ids is None:\n'
                          '                                    raise ValueError("Server did not return requested token_ids")\n'
                          '                                if ids:\n'
                          '                                    token_times.append(timestamp)\n'
                          '                                    token_counts.append(len(ids))')
    source = replace_once(source, "    return output", "    _TOKEN_TIMELINES[output.start_time] = {\n"
                          '        "timestamps": token_times, "counts": token_counts,\n'
                          '        "output_tokens": output.output_tokens, "success": output.success,\n'
                          '        "request_id": request_func_input.request_id,\n'
                          '        "prompt": request_func_input.prompt,\n'
                          '    }\n    return output')
    endpoint.__dict__["_TOKEN_TIMELINES"] = {}
    exec(compile(source, "<client-only-token-timeline>", "exec"), endpoint.__dict__)
    endpoint.ASYNC_REQUEST_FUNCS["vllm"] = endpoint.async_request_openai_completions


def attach_timeline():
    directory = Path(sys.argv[sys.argv.index("--result-dir") + 1])
    filename = sys.argv[sys.argv.index("--result-filename") + 1]
    path = directory / filename
    result = json.loads(path.read_text())
    records = [endpoint._TOKEN_TIMELINES[start] for start in result["start_times"]]
    for i, (record, expected) in enumerate(zip(records, result["output_lens"], strict=True)):
        assert record["success"], (i, record)
        assert sum(record["counts"]) == expected, (i, sum(record["counts"]), expected)
        assert len(record["timestamps"]) == len(record["counts"]) > 0
    prompt_records = [{"index": i, "request_id": rec["request_id"],
                       "input_tokens": result["input_lens"][i], "prompt": rec["prompt"],
                       "prompt_sha256": hashlib.sha256(json.dumps(rec["prompt"], ensure_ascii=False,
                         separators=(",", ":")).encode()).hexdigest()}
                      for i, rec in enumerate(records)]
    (directory / "sampled_prompts.json").write_text(json.dumps(prompt_records, ensure_ascii=False, indent=2) + "\n")
    result["chunk_timestamps"] = [record["timestamps"] for record in records]
    result["chunk_token_counts"] = [record["counts"] for record in records]
    result["token_timeline_method"] = "client SSE arrival perf_counter timestamps, exact len(choice.token_ids) per chunk; no retokenization"
    path.write_text(json.dumps(result, indent=2) + "\n")
    (directory / "token_timeline_validation.json").write_text(json.dumps({
        "passed": True, "requests": len(records),
        "tokens": sum(sum(record["counts"]) for record in records),
        "count_matches_usage_for_every_request": True,
        "return_token_ids": True, "inference_code_modified": False,
    }, indent=2) + "\n")
    print("Validated exact SSE token counts and timestamps:", path, flush=True)
