# Engine beam search

Engine beam search runs every beam of a request as a normal decode row inside
the scheduler. The encoder runs once. Sibling beams share that encoder output
and the cross-attention KV blocks. Decoder KV blocks are shared by reference;
only the last partial block is copied when a beam forks.

The default is unchanged: beam search stays a loop of one-token requests in
the client.

## Enable

```bash
vllm serve openai/whisper-large-v3 --beam-search-impl engine
```

The same switch is the environment variable `VLLM_BEAM_SEARCH_IMPL=engine`.
The default for both is `frontend`.

`--max-num-seqs` has to hold `beam_width` sequences per concurrent request.
A request whose beam is wider than `--max-num-seqs` is rejected before it
runs. A request that fits, but not while other sequences occupy the slots,
stays queued until `beam_width` rows are free. `--max-logprobs` has to be at
least `2 * beam_width` (the default of 20 covers beam width 10). Scores are
processed logprobs, so repetition penalties and logits processors are part of
the ranking. Returned logprobs for every request on that engine use processed
logprobs.

Async scheduling stays on. A beam row is not given a placeholder token: the
next token does not exist until this step's logprobs have been selected, and
scheduling it earlier would feed the slot's previous sample into the model.
Greedy and other non-beam requests on the same engine still overlap
scheduling with GPU work. `--no-async-scheduling` is not required. Turning it
on would apply to every request on that engine, including greedy ones.

A transcription or translation request with `use_beam_search: true` then
makes one `generate` call. `n` is the beam width. The search uses CTranslate2
stopping with patience 1 and length penalty 1: it stops once `beam_width`
hypotheses have finished, instead of always running to `max_tokens`. The
response is the single best hypothesis.

Offline, pass `beam_width` on `SamplingParams` while the flag is on:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="openai/whisper-large-v3", beam_search_impl="engine")
params = SamplingParams(temperature=0, max_tokens=200, beam_width=2)
```

With the flag left at `frontend`, `SamplingParams.beam_width` is ignored and
`LLM.beam_search` is the client loop. Whisper's frontend loop passes
`patience=1` as well. Other callers keep the old search, which runs until
`max_tokens`, because `BeamSearchParams.patience` defaults to infinity.

## Whisper timestamps

Timestamp masking is a logits processor. Register it and pass the token ids
on the request:

```bash
vllm serve openai/whisper-large-v3 \
  --beam-search-impl engine \
  --logits-processors vllm.model_executor.models.whisper_logits:WhisperTimestampLogitsProcessor
```

The argument is `module:Type`. A dotted path is rejected.

`SamplingParams.extra_args` then needs `whisper_no_timestamps_token_id` and
`whisper_eos_token_id`. Optional keys are `whisper_timestamp_begin` (defaults
to the no-timestamps id plus one) and `whisper_max_initial_timestamp_index`.
Requests that omit the keys are left unchanged. If the decoder prompt already
ends in a timestamp such as `<|0.00|>`, that token is the opening timestamp
and the first generated token is text, not a second opening timestamp.
