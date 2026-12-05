# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whisper timestamp logit rules.

The masking matches Hugging Face ``WhisperTimeStampLogitsProcessor`` and the
OpenAI / faster-whisper timestamp constraints:

* ``<|notimestamps|>`` is suppressed.
* Timestamp tokens appear in pairs, except immediately before EOS.
* Timestamps are monotonic. The second token of a pair may repeat the first.
* The first generated token is a timestamp, capped by
  ``max_initial_timestamp_index``, unless the decoder prompt already ends
  in a timestamp. That token is the opening timestamp, so the next token
  is text.
* If the total probability of timestamp tokens exceeds the best text token,
  the step is forced to a timestamp.
"""

from __future__ import annotations

import math

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

NEG_INF = float("-inf")
_TRITON_MASK_FAILED = False
_VOCAB_IDS: dict[tuple[str, int | None, int], torch.Tensor] = {}


def apply_whisper_timestamp_logits(
    generated: list[int],
    logits: list[float],
    *,
    timestamp_begin: int,
    no_timestamps_token_id: int,
    eos_token_id: int,
    max_initial_timestamp_index: int | None = None,
    detect_timestamp_from_logprob: bool = True,
    prompt_last_token: int | None = None,
) -> list[float]:
    """Return ``logits`` with illegal Whisper timestamp positions set to -inf.

    ``generated`` is the tokens sampled so far, not including the decoder
    prompt. ``logits`` is one unnormalized row. ``prompt_last_token`` is the
    last decoder-prompt id. When it is already a timestamp, it counts as the
    opening timestamp and the first generated token is not forced to be one.
    """
    scores = list(logits)
    vocab = len(scores)
    if not 0 <= no_timestamps_token_id < vocab:
        raise ValueError(
            f"no_timestamps_token_id {no_timestamps_token_id} is outside vocab {vocab}"
        )
    scores[no_timestamps_token_id] = NEG_INF

    prompt_opened = (
        prompt_last_token is not None and prompt_last_token >= timestamp_begin
    )
    if prompt_opened:
        assert prompt_last_token is not None
        history = [prompt_last_token, *generated]
    else:
        history = list(generated)

    last_was_timestamp = bool(history) and history[-1] >= timestamp_begin
    penultimate_was_timestamp = len(history) < 2 or history[-2] >= timestamp_begin

    if last_was_timestamp:
        if penultimate_was_timestamp:
            _fill(scores, timestamp_begin, vocab, NEG_INF)
        else:
            _fill(scores, 0, min(eos_token_id, vocab), NEG_INF)

    timestamps = [token for token in history if token >= timestamp_begin]
    # Nothing below timestamp_begin is a timestamp, so this starts as a no-op.
    timestamp_last = timestamp_begin
    if timestamps:
        if last_was_timestamp and not penultimate_was_timestamp:
            # Closing a pair may repeat the timestamp that opened it.
            timestamp_last = timestamps[-1]
        else:
            timestamp_last = timestamps[-1] + 1
    _fill(scores, timestamp_begin, min(timestamp_last, vocab), NEG_INF)

    if not generated and not prompt_opened:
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


def apply_whisper_timestamp_logits_batch(
    token_ids: torch.Tensor,
    logits: torch.Tensor,
    prompt_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    timestamp_begin: torch.Tensor,
    no_timestamps_token_id: torch.Tensor,
    eos_token_id: torch.Tensor,
    max_initial_timestamp_index: torch.Tensor,
    active: torch.Tensor,
    detect_timestamp_from_logprob: bool = True,
    uniform_timestamp_begin: int | None = None,
) -> torch.Tensor:
    """Mask a batch of rows with the same rules as the Python function.

    ``token_ids`` is ``[batch, seq]`` and already includes the decoder prompt.
    ``logits`` is updated in place. ``max_initial_timestamp_index`` uses ``-1``
    when the cap is unset. Inactive rows are left unchanged.
    ``uniform_timestamp_begin`` is set when every active row shares that
    timestamp id, so the mass check can slice the vocab instead of masking it.
    """
    scores = logits
    batch, vocab = scores.shape
    if batch == 0 or vocab == 0:
        return scores
    device = scores.device
    rows = torch.arange(batch, device=device)

    width = token_ids.shape[1]
    prompt_lens = prompt_lens.to(dtype=torch.long, device=device)
    seq_lens = seq_lens.to(dtype=torch.long, device=device)
    timestamp_begin = timestamp_begin.to(dtype=torch.long, device=device)
    eos_token_id = eos_token_id.to(dtype=torch.long, device=device)
    max_initial = max_initial_timestamp_index.to(dtype=torch.long, device=device)
    no_timestamps_token_id = no_timestamps_token_id.to(dtype=torch.long, device=device)
    token_ids = token_ids.to(device=device)
    active = active.to(device=device, dtype=torch.bool)

    prompt_last_idx = (prompt_lens - 1).clamp(min=0, max=width - 1)
    prompt_last = token_ids[rows, prompt_last_idx]
    prompt_opened = (prompt_lens > 0) & (prompt_last >= timestamp_begin)
    gen_len = (seq_lens - prompt_lens).clamp(min=0)
    last_idx = (seq_lens - 1).clamp(min=0, max=width - 1)
    prev_idx = (seq_lens - 2).clamp(min=0, max=width - 1)
    tok_at_end = token_ids[rows, last_idx]
    tok_before_end = token_ids[rows, prev_idx]

    hist_len = gen_len + prompt_opened.to(gen_len.dtype)
    last = torch.where(gen_len > 0, tok_at_end, prompt_last)
    last_was_ts = (hist_len > 0) & (last >= timestamp_begin)
    penultimate = torch.where(gen_len >= 2, tok_before_end, prompt_last)
    penultimate_was_ts = (hist_len < 2) | (penultimate >= timestamp_begin)

    pos = torch.arange(width, device=device).unsqueeze(0)
    in_gen = (pos >= prompt_lens.unsqueeze(1)) & (pos < seq_lens.unsqueeze(1))
    in_prompt_last = prompt_opened.unsqueeze(1) & (pos == prompt_last_idx.unsqueeze(1))
    in_hist = in_gen | in_prompt_last
    is_ts_pos = in_hist & (token_ids >= timestamp_begin.unsqueeze(1))
    missing = torch.full((batch, width), -1, device=device)
    ts_pos = torch.where(is_ts_pos, pos.expand(batch, width), missing)
    last_ts_pos = ts_pos.max(dim=1).values
    any_ts = last_ts_pos >= 0
    last_ts_id = token_ids[rows, last_ts_pos.clamp(min=0)]
    repeat = any_ts & last_was_ts & ~penultimate_was_ts
    advance = any_ts & ~repeat
    ts_floor = torch.where(
        repeat,
        last_ts_id,
        torch.where(advance, last_ts_id + 1, timestamp_begin),
    )
    force_first = active & (gen_len == 0) & ~prompt_opened

    _apply_structural_mask(
        scores,
        active,
        timestamp_begin,
        no_timestamps_token_id,
        eos_token_id,
        max_initial,
        ts_floor,
        last_was_ts,
        penultimate_was_ts,
        force_first,
    )
    if detect_timestamp_from_logprob:
        _force_timestamp_mass(scores, active, timestamp_begin, uniform_timestamp_begin)
    return scores


def _vocab_arange(vocab: int, device: torch.device) -> torch.Tensor:
    key = (device.type, device.index, vocab)
    cached = _VOCAB_IDS.get(key)
    if cached is None or cached.device != device:
        cached = torch.arange(vocab, device=device)
        _VOCAB_IDS[key] = cached
    return cached


def _apply_structural_mask(
    scores: torch.Tensor,
    active: torch.Tensor,
    timestamp_begin: torch.Tensor,
    no_timestamps_token_id: torch.Tensor,
    eos_token_id: torch.Tensor,
    max_initial: torch.Tensor,
    ts_floor: torch.Tensor,
    last_was_ts: torch.Tensor,
    penultimate_was_ts: torch.Tensor,
    force_first: torch.Tensor,
) -> None:
    global _TRITON_MASK_FAILED
    if scores.is_cuda and HAS_TRITON and not _TRITON_MASK_FAILED:
        try:
            _mask_triton(
                scores,
                active,
                timestamp_begin,
                no_timestamps_token_id,
                eos_token_id,
                max_initial,
                ts_floor,
                last_was_ts,
                penultimate_was_ts,
                force_first,
            )
            return
        except Exception:
            _TRITON_MASK_FAILED = True
            logger.exception(
                "Whisper timestamp Triton mask failed; using the torch mask."
            )
    _mask_torch(
        scores,
        active,
        timestamp_begin,
        no_timestamps_token_id,
        eos_token_id,
        max_initial,
        ts_floor,
        last_was_ts,
        penultimate_was_ts,
        force_first,
    )


def _mask_torch(
    scores: torch.Tensor,
    active: torch.Tensor,
    timestamp_begin: torch.Tensor,
    no_timestamps_token_id: torch.Tensor,
    eos_token_id: torch.Tensor,
    max_initial: torch.Tensor,
    ts_floor: torch.Tensor,
    last_was_ts: torch.Tensor,
    penultimate_was_ts: torch.Tensor,
    force_first: torch.Tensor,
) -> None:
    batch, vocab = scores.shape
    device = scores.device
    rows = torch.arange(batch, device=device)
    vocab_ids = _vocab_arange(vocab, device).unsqueeze(0)
    is_timestamp_col = vocab_ids >= timestamp_begin.unsqueeze(1)
    ban_no_ts = torch.zeros_like(is_timestamp_col)
    in_vocab = (no_timestamps_token_id >= 0) & (no_timestamps_token_id < vocab)
    safe_id = no_timestamps_token_id.clamp(0, vocab - 1)
    ban_no_ts[rows, safe_id] = active & in_vocab
    mask_all_ts = (active & last_was_ts & penultimate_was_ts).unsqueeze(1)
    mask_text = (active & last_was_ts & ~penultimate_was_ts).unsqueeze(1) & (
        vocab_ids < eos_token_id.unsqueeze(1)
    )
    mask_mono = (
        active.unsqueeze(1) & is_timestamp_col & (vocab_ids < ts_floor.unsqueeze(1))
    )
    mask_non_ts = force_first.unsqueeze(1) & ~is_timestamp_col
    has_cap = force_first & (max_initial >= 0)
    cap = timestamp_begin + max_initial
    mask_cap = has_cap.unsqueeze(1) & (vocab_ids > cap.unsqueeze(1))
    mask = (
        ban_no_ts
        | (mask_all_ts & is_timestamp_col)
        | mask_text
        | mask_mono
        | mask_non_ts
        | mask_cap
    )
    scores.masked_fill_(mask, NEG_INF)


def _force_timestamp_mass(
    scores: torch.Tensor,
    active: torch.Tensor,
    timestamp_begin: torch.Tensor,
    uniform_timestamp_begin: int | None,
) -> None:
    """Force a timestamp when timestamp mass beats the best text logit.

    Subtracting the same logsumexp from both sides cancels, so this compares
    the raw timestamp logsumexp with the raw text max. No log_softmax copy.
    """
    _batch, vocab = scores.shape
    if vocab == 0:
        return
    ts0 = uniform_timestamp_begin
    if ts0 is not None and 0 < ts0 < vocab:
        ts_mass = torch.logsumexp(scores[:, ts0:], dim=-1)
        text_max = scores[:, :ts0].amax(dim=-1)
        force = active & (ts_mass > text_max)
        scores[:, :ts0].masked_fill_(force.unsqueeze(1), NEG_INF)
        return
    vocab_ids = _vocab_arange(vocab, scores.device)
    is_ts = vocab_ids >= timestamp_begin.unsqueeze(1)
    ts_mass = torch.logsumexp(scores.masked_fill(~is_ts, NEG_INF), dim=-1)
    text_max = scores.masked_fill(is_ts, NEG_INF).amax(dim=-1)
    force = active & (ts_mass > text_max)
    scores.masked_fill_(force.unsqueeze(1) & ~is_ts, NEG_INF)


def _mask_triton(
    scores: torch.Tensor,
    active: torch.Tensor,
    timestamp_begin: torch.Tensor,
    no_timestamps_token_id: torch.Tensor,
    eos_token_id: torch.Tensor,
    max_initial: torch.Tensor,
    ts_floor: torch.Tensor,
    last_was_ts: torch.Tensor,
    penultimate_was_ts: torch.Tensor,
    force_first: torch.Tensor,
) -> None:
    batch, vocab = scores.shape
    block = 1024
    grid = (batch, triton.cdiv(vocab, block))
    _whisper_ts_mask_kernel[grid](
        scores,
        scores.stride(0),
        active.to(torch.int32),
        timestamp_begin.to(torch.int32),
        no_timestamps_token_id.to(torch.int32),
        eos_token_id.to(torch.int32),
        max_initial.to(torch.int32),
        ts_floor.to(torch.int32),
        last_was_ts.to(torch.int32),
        penultimate_was_ts.to(torch.int32),
        force_first.to(torch.int32),
        vocab,
        BLOCK=block,
    )


if HAS_TRITON:

    @triton.jit
    def _whisper_ts_mask_kernel(
        logits_ptr,
        logits_stride,
        active_ptr,
        begin_ptr,
        no_ts_ptr,
        eos_ptr,
        cap_ptr,
        floor_ptr,
        last_was_ptr,
        penult_ptr,
        force_first_ptr,
        vocab,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        if tl.load(active_ptr + row) == 0:
            return
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < vocab
        logits = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=0.0)
        begin = tl.load(begin_ptr + row)
        no_ts = tl.load(no_ts_ptr + row)
        eos = tl.load(eos_ptr + row)
        cap = tl.load(cap_ptr + row)
        floor = tl.load(floor_ptr + row)
        last_was = tl.load(last_was_ptr + row)
        penult = tl.load(penult_ptr + row)
        force_first = tl.load(force_first_ptr + row)
        ban = cols == no_ts
        ban = ban | ((last_was != 0) & (penult != 0) & (cols >= begin))
        ban = ban | ((last_was != 0) & (penult == 0) & (cols < eos))
        ban = ban | ((cols >= begin) & (cols < floor))
        ban = ban | ((force_first != 0) & (cols < begin))
        has_cap = (force_first != 0) & (cap >= 0)
        ban = ban | (has_cap & (cols > (begin + cap)))
        logits = tl.where(ban, float("-inf"), logits)
        tl.store(logits_ptr + row * logits_stride + cols, logits, mask=mask)
