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
) -> torch.Tensor:
    """Mask a batch of rows with the same rules as the Python function.

    ``token_ids`` is ``[batch, seq]`` and already includes the decoder prompt.
    ``max_initial_timestamp_index`` uses ``-1`` when the cap is unset. Inactive
    rows are left unchanged. The vocab axis is masked with tensor ops.
    """
    scores = logits.clone()
    batch, vocab = scores.shape
    if batch == 0:
        return scores
    device = scores.device
    rows = torch.arange(batch, device=device)
    neg = torch.tensor(float("-inf"), dtype=scores.dtype, device=device)
    current = scores[rows, no_timestamps_token_id]
    scores[rows, no_timestamps_token_id] = torch.where(active, neg, current)

    width = token_ids.shape[1]
    prompt_lens = prompt_lens.to(dtype=torch.long, device=device)
    seq_lens = seq_lens.to(dtype=torch.long, device=device)
    timestamp_begin = timestamp_begin.to(dtype=torch.long, device=device)
    eos_token_id = eos_token_id.to(dtype=torch.long, device=device)
    max_initial = max_initial_timestamp_index.to(dtype=torch.long, device=device)
    token_ids = token_ids.to(device=device)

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

    vocab_ids = torch.arange(vocab, device=device).unsqueeze(0)
    is_timestamp_col = vocab_ids >= timestamp_begin.unsqueeze(1)
    mask_all_ts = (active & last_was_ts & penultimate_was_ts).unsqueeze(1)
    mask_text = (active & last_was_ts & ~penultimate_was_ts).unsqueeze(1) & (
        vocab_ids < eos_token_id.unsqueeze(1)
    )
    mask_mono = (
        active.unsqueeze(1) & is_timestamp_col & (vocab_ids < ts_floor.unsqueeze(1))
    )
    force_first = active & (gen_len == 0) & ~prompt_opened
    mask_non_ts = force_first.unsqueeze(1) & ~is_timestamp_col
    has_cap = force_first & (max_initial >= 0)
    cap = timestamp_begin + max_initial
    mask_cap = has_cap.unsqueeze(1) & (vocab_ids > cap.unsqueeze(1))
    mask = (
        (mask_all_ts & is_timestamp_col)
        | mask_text
        | mask_mono
        | mask_non_ts
        | mask_cap
    )
    scores = scores.masked_fill(mask, float("-inf"))

    if detect_timestamp_from_logprob and vocab > 0:
        row_ok = torch.isfinite(scores).any(dim=-1)
        safe = torch.where(row_ok.unsqueeze(1), scores, torch.zeros_like(scores))
        logprobs = torch.log_softmax(safe, dim=-1)
        ts_lp = logprobs.masked_fill(~is_timestamp_col, float("-inf"))
        text_lp = logprobs.masked_fill(is_timestamp_col, float("-inf"))
        ts_mass = torch.logsumexp(ts_lp, dim=-1)
        text_max = text_lp.max(dim=-1).values
        force = active & row_ok & (ts_mass > text_max)
        scores = scores.masked_fill(
            force.unsqueeze(1) & ~is_timestamp_col, float("-inf")
        )
    return scores
