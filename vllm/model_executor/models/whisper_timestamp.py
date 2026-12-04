# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whisper timestamp logit rules.

The masking matches Hugging Face ``WhisperTimeStampLogitsProcessor`` and the
OpenAI / faster-whisper timestamp constraints:

* ``<|notimestamps|>`` is suppressed.
* Timestamp tokens appear in pairs, except immediately before EOS.
* Timestamps are monotonic. The second token of a pair may repeat the first.
* The first generated token is a timestamp, capped by
  ``max_initial_timestamp_index``.
* If the total probability of timestamp tokens exceeds the best text token,
  the step is forced to a timestamp.
"""

from __future__ import annotations

import math

NEG_INF = float("-inf")


def apply_whisper_timestamp_logits(
    generated: list[int],
    logits: list[float],
    *,
    timestamp_begin: int,
    no_timestamps_token_id: int,
    eos_token_id: int,
    max_initial_timestamp_index: int | None = None,
    detect_timestamp_from_logprob: bool = True,
) -> list[float]:
    """Return ``logits`` with illegal Whisper timestamp positions set to -inf.

    ``generated`` is the tokens sampled so far, not including the decoder
    prompt. ``logits`` is one unnormalized row.
    """
    scores = list(logits)
    vocab = len(scores)
    if not 0 <= no_timestamps_token_id < vocab:
        raise ValueError(
            f"no_timestamps_token_id {no_timestamps_token_id} is outside vocab {vocab}"
        )
    scores[no_timestamps_token_id] = NEG_INF

    last_was_timestamp = bool(generated) and generated[-1] >= timestamp_begin
    penultimate_was_timestamp = (
        len(generated) < 2 or generated[-2] >= timestamp_begin
    )

    if last_was_timestamp:
        if penultimate_was_timestamp:
            _fill(scores, timestamp_begin, vocab, NEG_INF)
        else:
            _fill(scores, 0, min(eos_token_id, vocab), NEG_INF)

    timestamps = [token for token in generated if token >= timestamp_begin]
    # Nothing below timestamp_begin is a timestamp, so this starts as a no-op.
    timestamp_last = timestamp_begin
    if timestamps:
        if last_was_timestamp and not penultimate_was_timestamp:
            # Closing a pair may repeat the timestamp that opened it.
            timestamp_last = timestamps[-1]
        else:
            timestamp_last = timestamps[-1] + 1
    _fill(scores, timestamp_begin, min(timestamp_last, vocab), NEG_INF)

    if not generated:
        _fill(scores, 0, min(timestamp_begin, vocab), NEG_INF)
        if max_initial_timestamp_index is not None:
            last_allowed = timestamp_begin + max_initial_timestamp_index
            _fill(scores, last_allowed + 1, vocab, NEG_INF)

    if detect_timestamp_from_logprob and timestamp_begin < vocab:
        logprobs = _log_softmax(scores)
        timestamp_logprob = _logsumexp(logprobs[timestamp_begin:])
        text = logprobs[:timestamp_begin]
        max_text = max(text) if text else NEG_INF
        if timestamp_logprob > max_text:
            _fill(scores, 0, min(timestamp_begin, vocab), NEG_INF)
    return scores


def _fill(scores: list[float], start: int, end: int, value: float) -> None:
    start = max(start, 0)
    end = min(end, len(scores))
    for i in range(start, end):
        scores[i] = value


def _log_softmax(scores: list[float]) -> list[float]:
    finite = [s for s in scores if math.isfinite(s)]
    if not finite:
        return [NEG_INF] * len(scores)
    base = _logsumexp(finite)
    return [s - base if math.isfinite(s) else NEG_INF for s in scores]


def _logsumexp(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return NEG_INF
    peak = max(finite)
    return peak + math.log(sum(math.exp(v - peak) for v in finite))
