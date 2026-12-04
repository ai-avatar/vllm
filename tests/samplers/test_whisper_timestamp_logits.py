# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whisper timestamp logit rules, without a model or a GPU."""

import math

from vllm.model_executor.models.whisper_timestamp import (
    apply_whisper_timestamp_logits,
)

# Tiny stand-in for the Whisper layout: text, EOS, <|notimestamps|>, timestamps.
EOS = 5
NO_TS = 6
TS0 = 7  # <|0.00|>
VOCAB = 12


def _row() -> list[float]:
    return [float(i) for i in range(VOCAB)]


def _apply(generated: list[int], logits: list[float] | None = None, **kwargs):
    kwargs.setdefault("detect_timestamp_from_logprob", False)
    return apply_whisper_timestamp_logits(
        generated,
        _row() if logits is None else logits,
        timestamp_begin=TS0,
        no_timestamps_token_id=NO_TS,
        eos_token_id=EOS,
        **kwargs,
    )


def _finite(scores: list[float], start: int, end: int) -> list[int]:
    return [i for i in range(start, end) if math.isfinite(scores[i])]


def test_suppresses_no_timestamps_token():
    scores = _apply([1, 2])
    assert math.isinf(scores[NO_TS]) and scores[NO_TS] < 0
    assert math.isfinite(scores[1])


def test_first_token_is_timestamp_and_respects_max_initial():
    scores = _apply([], max_initial_timestamp_index=1)
    assert _finite(scores, 0, VOCAB) == [TS0, TS0 + 1]
    assert all(math.isinf(scores[i]) for i in range(TS0))


def test_lone_timestamp_is_followed_by_text():
    # Hugging Face treats a length-1 sequence as "penultimate was a
    # timestamp", so the next token is text rather than another timestamp.
    scores = _apply([TS0])
    assert all(math.isinf(scores[i]) for i in range(TS0, VOCAB))
    assert math.isfinite(scores[1])
    assert math.isfinite(scores[EOS])


def test_open_timestamp_must_close_or_end():
    # A timestamp after text must be closed by a timestamp or ended by EOS.
    scores = _apply([1, TS0])
    assert all(math.isinf(scores[i]) for i in range(EOS))
    assert math.isfinite(scores[EOS])
    # Closing the pair may repeat the timestamp that opened it.
    assert math.isfinite(scores[TS0])
    assert math.isinf(scores[1])


def test_after_a_closed_pair_timestamps_are_masked():
    scores = _apply([TS0, TS0])
    assert all(math.isinf(scores[i]) for i in range(TS0, VOCAB))
    assert math.isfinite(scores[1])


def test_timestamps_are_monotonic():
    # A text token after a pair forbids timestamps below the last one.
    scores = _apply([TS0 + 2, TS0 + 2, 1])
    assert all(math.isinf(scores[i]) for i in range(TS0, TS0 + 3))
    assert math.isfinite(scores[TS0 + 3])


def test_timestamp_mass_forces_a_timestamp():
    logits = [0.0] * VOCAB
    # One text token is good, but the timestamp bins together are better.
    logits[1] = 1.0
    for i in range(TS0, VOCAB):
        logits[i] = 1.0
    scores = _apply([TS0, TS0, 1], logits, detect_timestamp_from_logprob=True)
    assert all(math.isinf(scores[i]) for i in range(TS0))
    assert any(math.isfinite(scores[i]) for i in range(TS0, VOCAB))


def test_timestamp_mass_can_be_disabled():
    logits = [0.0] * VOCAB
    logits[1] = 0.0
    for i in range(TS0, VOCAB):
        logits[i] = 5.0
    scores = _apply([1], logits, detect_timestamp_from_logprob=False)
    assert math.isfinite(scores[1])
