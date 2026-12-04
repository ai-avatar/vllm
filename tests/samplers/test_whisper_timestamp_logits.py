# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whisper timestamp logit rules, without a model or a GPU."""

import math

import pytest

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


def test_prompt_timestamp_is_not_opened_again():
    # The decoder prompt already ends in <|0.00|>. The next token is text.
    scores = _apply([], prompt_last_token=TS0)
    assert all(math.isinf(scores[i]) for i in range(TS0, VOCAB))
    assert math.isfinite(scores[1])
    assert math.isfinite(scores[EOS])


def test_prompt_timestamp_is_the_monotonic_floor():
    scores = _apply([1], prompt_last_token=TS0)
    assert math.isinf(scores[TS0])
    assert math.isfinite(scores[TS0 + 1])


def test_tensor_mask_matches_python_rules():
    import torch

    from vllm.model_executor.models.whisper_timestamp import (
        apply_whisper_timestamp_logits_batch,
    )

    cases = [
        ([], None, False),
        ([], TS0, False),
        ([TS0], None, False),
        ([1, TS0], None, False),
        ([TS0, TS0], None, False),
        ([TS0 + 2, TS0 + 2, 1], None, False),
        ([1], TS0, False),
        ([TS0, TS0, 1], None, True),
    ]
    for generated, prompt_last, detect in cases:
        prompt = [1, 2]
        if prompt_last is not None:
            prompt.append(prompt_last)
        seq = prompt + generated
        width = len(seq) + 2
        row = seq + [0] * (width - len(seq))
        logits = torch.tensor([_row()], dtype=torch.float32)
        masked = apply_whisper_timestamp_logits_batch(
            torch.tensor([row], dtype=torch.long),
            logits,
            torch.tensor([len(prompt)]),
            torch.tensor([len(seq)]),
            torch.tensor([TS0]),
            torch.tensor([NO_TS]),
            torch.tensor([EOS]),
            torch.tensor([-1]),
            torch.tensor([True]),
            detect_timestamp_from_logprob=detect,
        )
        pure = apply_whisper_timestamp_logits(
            generated,
            _row(),
            timestamp_begin=TS0,
            no_timestamps_token_id=NO_TS,
            eos_token_id=EOS,
            detect_timestamp_from_logprob=detect,
            prompt_last_token=prompt_last,
        )
        got = masked[0].tolist()
        assert [math.isfinite(v) for v in got] == [math.isfinite(v) for v in pure], (
            generated,
            prompt_last,
            detect,
        )
        for got_i, pure_i in zip(got, pure):
            if math.isfinite(got_i):
                assert got_i == pytest.approx(pure_i)


def test_processor_uses_the_prompt_timestamp_and_leaves_other_rows():
    import numpy as np
    import torch

    from vllm.model_executor.models.whisper_logits import (
        WhisperTimestampLogitsProcessor,
    )
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext

    prompt = [1, 2, TS0]
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row], dtype=torch.long)

    class _Buf:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.gpu = tensor

    proc = WhisperTimestampLogitsProcessor.__new__(WhisperTimestampLogitsProcessor)
    proc._cfg = [
        {
            "timestamp_begin": TS0,
            "no_timestamps_token_id": NO_TS,
            "eos_token_id": EOS,
            "max_initial_timestamp_index": None,
        },
        None,
    ]
    proc.req_states = type(
        "S",
        (),
        {
            "prompt_len": _Buf(torch.tensor([len(prompt), len(prompt)])),
            "all_token_ids": _Buf(tokens),
        },
    )()
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)
    ctx = LogitsContext(
        expanded_idx_mapping=torch.tensor([0, 1]),
        idx_mapping=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1]),
        expanded_local_pos=torch.zeros(2, dtype=torch.long),
        input_ids=torch.zeros(2, dtype=torch.long),
        pos=torch.zeros(2, dtype=torch.long),
        seq_lens_upper_bound_np=np.array([len(prompt), len(prompt)]),
    )
    out = proc.apply(logits.clone(), ctx)
    assert torch.equal(out[1], logits[1])
    assert all(math.isinf(out[0, i].item()) for i in range(TS0, VOCAB))
    assert math.isfinite(out[0, 1].item())


def test_timestamp_mass_can_be_disabled():
    logits = [0.0] * VOCAB
    logits[1] = 0.0
    for i in range(TS0, VOCAB):
        logits[i] = 5.0
    scores = _apply([1], logits, detect_timestamp_from_logprob=False)
    assert math.isfinite(scores[1])
