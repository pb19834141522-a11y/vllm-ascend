"""Explicit all-request-active windows for native token-output timelines."""


def enqueue_streaming(llm, prompts, sampling, name):
    """Bypass offline LLM._add_request, which forces FINAL_ONLY in this build."""
    request_indices = {}
    for index, prompt in enumerate(prompts):
        rendered = llm._preprocess_cmpl_one(prompt)
        # add_request returns a randomized INTERNAL ID. RequestOutput carries
        # the external ID supplied here, so retain that ID for token alignment.
        external_id = f"{name}:{index}"
        llm.llm_engine.add_request(external_id, rendered, sampling)
        request_indices[external_id] = index
    return request_indices


def ordered_token_ids(records):
    return [
        row["ids"] for row in sorted(records.values(), key=lambda r: r["prompt_index"])
    ]


def active_plateau(records, required=True):
    first = max(row["times"][0] for row in records.values())
    last = min(row["times"][-1] for row in records.values())
    tokens = sum(
        count
        for row in records.values()
        for when, count in zip(row["times"], row["counts"], strict=True)
        if first < when < last
    )
    if last <= first or not tokens:
        if required:
            raise RuntimeError("No common all-request-active plateau")
        return first, last, 0, None
    return first, last, tokens, tokens / (last - first)
