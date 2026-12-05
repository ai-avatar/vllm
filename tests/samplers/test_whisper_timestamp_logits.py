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


def _active_params():
    from vllm.sampling_params import SamplingParams

    return SamplingParams(
        max_tokens=8,
        extra_args={
            "whisper_timestamp_begin": TS0,
            "whisper_no_timestamps_token_id": NO_TS,
            "whisper_eos_token_id": EOS,
        },
    )


def _processor(tokens, prompt_lens, *, nslots: int = 4, active: int = 1):
    import torch

    from vllm.model_executor.models.whisper_logits import (
        WhisperTimestampLogitsProcessor,
    )
    from vllm.sampling_params import SamplingParams

    class _Buf:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.gpu = tensor

    class _State:
        device = tokens.device
        max_num_reqs = nslots
        prompt_len = _Buf(torch.tensor(prompt_lens, device=tokens.device))
        all_token_ids = _Buf(tokens)

    proc = WhisperTimestampLogitsProcessor(None, _State())
    for slot in range(nslots):
        if slot < active:
            proc.add_request(slot, _active_params())
        else:
            proc.add_request(slot, SamplingParams(max_tokens=8))
    proc.apply_staged_writes()
    return proc


def _context(n: int, seq_len: int, padded_seq_lens: int | None = None):
    import numpy as np
    import torch

    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext

    host_len = padded_seq_lens or n
    seq_lens = np.zeros(host_len, dtype=np.int64)
    seq_lens[:n] = seq_len
    if host_len > n:
        seq_lens[n:] = 10**6
    return LogitsContext(
        expanded_idx_mapping=torch.arange(n),
        idx_mapping=torch.arange(n),
        idx_mapping_np=np.arange(n),
        expanded_local_pos=torch.zeros(n, dtype=torch.long),
        input_ids=torch.zeros(n, dtype=torch.long),
        pos=torch.full((n,), seq_len - 1, dtype=torch.long),
        seq_lens_upper_bound_np=seq_lens,
    )


def test_processor_uses_the_prompt_timestamp_and_leaves_other_rows():
    import torch

    prompt = [1, 2, TS0]
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row], dtype=torch.long)
    proc = _processor(tokens, [len(prompt), len(prompt)])
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)
    out = proc.apply(logits.clone(), _context(2, len(prompt)))
    assert torch.equal(out[1], logits[1])
    assert all(math.isinf(out[0, i].item()) for i in range(TS0, VOCAB))
    assert math.isfinite(out[0, 1].item())


def test_padded_seq_lens_do_not_crash_or_change_the_mask():
    # CUDA graphs pad seq_lens_upper_bound past the real batch. The old
    # processor built one tensor at the padded length and one at the real
    # length, and the size mismatch killed the engine.
    import torch

    prompt = [1, 2, TS0]
    n = 3
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row, row], dtype=torch.long)
    proc = _processor(tokens, [len(prompt)] * n, active=n)
    logits = torch.tensor([_row(), _row(), _row()], dtype=torch.float32)
    out = proc.apply(logits.clone(), _context(n, len(prompt), padded_seq_lens=40))
    assert out.shape[0] == n
    for i in range(n):
        assert all(math.isinf(out[i, j].item()) for j in range(TS0, VOCAB))
        assert math.isfinite(out[i, 1].item())


def test_apply_does_not_build_tensors_from_host_lists(monkeypatch):
    import torch

    prompt = [1, 2, TS0]
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row], dtype=torch.long)
    proc = _processor(tokens, [len(prompt), len(prompt)])
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)

    def _boom(*_args, **_kwargs):
        raise AssertionError("apply() built a tensor from host data")

    monkeypatch.setattr(torch, "tensor", _boom)
    out = proc.apply(logits.clone(), _context(2, len(prompt), padded_seq_lens=8))
    assert out.shape == logits.shape


def test_processor_failure_fails_the_rows_and_stays_up():
    import torch

    prompt = [1, 2, TS0]
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row], dtype=torch.long)
    proc = _processor(tokens, [len(prompt), len(prompt)], active=2)
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)

    def _crash(*_args, **_kwargs):
        raise RuntimeError(
            "The size of tensor a (40) must match the size of tensor b (38)"
        )

    proc._apply_impl = _crash
    out = proc.apply(logits.clone(), _context(2, len(prompt)))
    assert torch.isneginf(out).all()
    assert proc.failure_count == 2
    failed = proc.take_failures()
    assert [row for row, _message in failed] == [0, 1]
    assert all("40" in message for _row, message in failed)
    assert proc.take_failures() == []


def test_injected_processor_failure_leaves_the_other_row_masked():
    import torch

    from vllm.model_executor.models.whisper_logits import (
        collect_logits_processor_failures,
    )

    prompt = [1, 2, TS0]
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row, row], dtype=torch.long)
    proc = _processor(tokens, [len(prompt), len(prompt)], active=2)
    proc._fail_slots.add(1)
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)
    out = proc.apply(logits.clone(), _context(2, len(prompt)))
    # Row 0 still follows the prompt-timestamp rule. Row 1 is not sampled.
    assert all(math.isinf(out[0, i].item()) for i in range(TS0, VOCAB))
    assert math.isfinite(out[0, 1].item())
    assert torch.isneginf(out[1]).all()
    assert proc.failure_count == 1
    errors = collect_logits_processor_failures([proc], ["ok", "bad"])
    assert list(errors) == ["bad"]
    assert "injected" in errors["bad"]
    assert "ok" not in errors


def test_uniform_timestamp_mass_matches_the_per_row_path():
    import torch

    from vllm.model_executor.models.whisper_timestamp import (
        apply_whisper_timestamp_logits_batch,
    )

    prompt = [1, 2]
    seq = prompt + [1]
    width = len(seq) + 2
    row = seq + [0] * (width - len(seq))
    logits = torch.tensor([_row(), _row()], dtype=torch.float32)
    logits[0, 1] = 1.0
    logits[1, 1] = 1.0
    for i in range(TS0, VOCAB):
        logits[:, i] = 1.0
    common = dict(
        token_ids=torch.tensor([row, row], dtype=torch.long),
        prompt_lens=torch.tensor([len(prompt), len(prompt)]),
        seq_lens=torch.tensor([len(seq), len(seq)]),
        timestamp_begin=torch.tensor([TS0, TS0]),
        no_timestamps_token_id=torch.tensor([NO_TS, NO_TS]),
        eos_token_id=torch.tensor([EOS, EOS]),
        max_initial_timestamp_index=torch.tensor([-1, -1]),
        active=torch.tensor([True, True]),
    )
    per_row = apply_whisper_timestamp_logits_batch(
        logits=logits.clone(), **common, uniform_timestamp_begin=None
    )
    uniform = apply_whisper_timestamp_logits_batch(
        logits=logits.clone(), **common, uniform_timestamp_begin=TS0
    )
    assert torch.equal(torch.isfinite(per_row), torch.isfinite(uniform))


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="needs a CUDA device"
)
def test_odd_batch_with_cudagraph_padding_on_gpu():
    import torch

    prompt = [1, 2, TS0]
    n = 3
    width = 6
    row = prompt + [0] * (width - len(prompt))
    tokens = torch.tensor([row] * n, dtype=torch.long, device="cuda")
    proc = _processor(tokens, [len(prompt)] * n, active=n)
    ctx = _context(n, len(prompt), padded_seq_lens=8)
    ctx = type(ctx)(
        expanded_idx_mapping=ctx.expanded_idx_mapping.cuda(),
        idx_mapping=ctx.idx_mapping.cuda(),
        idx_mapping_np=ctx.idx_mapping_np,
        expanded_local_pos=ctx.expanded_local_pos.cuda(),
        input_ids=ctx.input_ids.cuda(),
        pos=ctx.pos.cuda(),
        seq_lens_upper_bound_np=ctx.seq_lens_upper_bound_np,
    )
    logits = torch.tensor([_row()] * n, dtype=torch.float32, device="cuda")
    from vllm.model_executor.models import whisper_timestamp as ts

    out = proc.apply(logits.clone(), ctx)
    # The fused kernel has to run. A compile failure falls back to torch and
    # would hide the launch-cost regression.
    assert ts.HAS_TRITON
    assert not ts._TRITON_MASK_FAILED
    ref = ts.apply_whisper_timestamp_logits_batch(
        tokens.cpu(),
        logits.cpu().clone(),
        prompt_lens=torch.tensor([len(prompt)] * n),
        seq_lens=torch.tensor([len(prompt)] * n),
        timestamp_begin=torch.tensor([TS0] * n),
        no_timestamps_token_id=torch.tensor([NO_TS] * n),
        eos_token_id=torch.tensor([EOS] * n),
        max_initial_timestamp_index=torch.tensor([-1] * n),
        active=torch.tensor([True] * n),
    )
    assert out.shape[0] == n
    assert torch.equal(out.cpu(), ref)
    for i in range(n):
        assert all(math.isinf(out[i, j].item()) for j in range(TS0, VOCAB))
        assert math.isfinite(out[i, 1].item())


def test_timestamp_mass_can_be_disabled():
    logits = [0.0] * VOCAB
    logits[1] = 0.0
    for i in range(TS0, VOCAB):
        logits[i] = 5.0
    scores = _apply([1], logits, detect_timestamp_from_logprob=False)
    assert math.isfinite(scores[1])
