# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CTranslate2 / faster-whisper beam selection.

One step takes the global top ``2 * beam_width`` tokens by joint logprob.
The first ``beam_width`` of those are the next beams. An EOS there (or the
last allowed step) is recorded as a finished hypothesis and, when it is not
the last step, the live slot is filled from the next non-EOS candidate.
Search stops once ``round(beam_width * patience)`` hypotheses exist, or the
last step is reached. Ranking divides the joint logprob by
``length ** length_penalty``, and the length counts the EOS token.

The first step has a single parent: only that row is expanded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Hypothesis:
    """A finished beam. ``tokens`` includes a trailing EOS when it stopped."""

    tokens: list[int]
    cum_logprob: float
    finish_reason: str  # "stop" or "length"


@dataclass
class BeamChoice:
    """One live beam after a step. ``tokens`` does not include a future EOS."""

    tokens: list[int]
    cum_logprob: float
    parent_index: int


@dataclass
class BeamStepResult:
    live: list[BeamChoice] = field(default_factory=list)
    finished: list[Hypothesis] = field(default_factory=list)
    stop: bool = False


def beam_score(
    cum_logprob: float, num_generated: int, length_penalty: float
) -> float:
    """Joint logprob normalized by length. Length includes EOS."""
    length = max(num_generated, 1)
    try:
        denom = length**length_penalty
    except OverflowError:
        denom = math.inf
    if denom == 0.0:
        return -math.inf if cum_logprob < 0 else 0.0
    return cum_logprob / denom


def select_beams(
    per_beam_logprobs: list[list[tuple[int, float]]],
    parent_tokens: list[list[int]],
    parent_cum_logprobs: list[float],
    *,
    beam_width: int,
    eos_token_ids: set[int],
    generated_before: int,
    max_tokens: int,
    patience: float,
    existing_finished: int,
    ignore_eos: bool = False,
) -> BeamStepResult:
    """Run one CTranslate2 beam step.

    ``per_beam_logprobs`` is, per parent, ``(token_id, logprob)`` pairs.
    Non-finite logprobs and duplicate token ids are dropped. ``generated_before``
    is how many tokens each parent has already produced.
    """
    if beam_width < 1:
        raise ValueError(f"beam_width must be positive, got {beam_width}")
    num_candidates = beam_width * 2
    is_last_step = generated_before + 1 >= max_tokens
    # The first expansion uses only the top parent, matching CTranslate2.
    rows = per_beam_logprobs[:1] if generated_before == 0 else per_beam_logprobs

    merged: list[tuple[float, int, int]] = []
    for beam_index, pairs in enumerate(rows):
        parent_cum = parent_cum_logprobs[beam_index]
        seen: set[int] = set()
        for token_id, logprob in pairs:
            if token_id in seen or not math.isfinite(logprob):
                continue
            seen.add(token_id)
            merged.append((parent_cum + logprob, beam_index, token_id))
    merged.sort(key=lambda item: (-item[0], item[1], item[2]))
    merged = merged[:num_candidates]

    result = BeamStepResult()
    # Candidates at index >= beam_width refill a slot whose top candidate was EOS.
    secondary = beam_width
    for k in range(min(beam_width, len(merged))):
        cum, parent_index, token_id = merged[k]
        is_eos = token_id in eos_token_ids and not ignore_eos
        if is_eos or is_last_step:
            result.finished.append(
                Hypothesis(
                    tokens=parent_tokens[parent_index] + [token_id],
                    cum_logprob=cum,
                    finish_reason="stop" if is_eos else "length",
                )
            )
            if not is_last_step:
                replacement, secondary = _next_non_eos(
                    merged, eos_token_ids, secondary, ignore_eos
                )
                if replacement is not None:
                    result.live.append(_choice(replacement, parent_tokens))
        else:
            result.live.append(
                BeamChoice(
                    tokens=parent_tokens[parent_index] + [token_id],
                    cum_logprob=cum,
                    parent_index=parent_index,
                )
            )

    max_finished = round(beam_width * patience) if math.isfinite(patience) else None
    result.stop = is_last_step or (
        max_finished is not None
        and existing_finished + len(result.finished) >= max_finished
    )
    if result.stop:
        # A stopped search does not extend the beams that were still live.
        result.live = []
    return result


def _choice(
    candidate: tuple[float, int, int], parent_tokens: list[list[int]]
) -> BeamChoice:
    cum, parent_index, token_id = candidate
    return BeamChoice(
        tokens=parent_tokens[parent_index] + [token_id],
        cum_logprob=cum,
        parent_index=parent_index,
    )


def _next_non_eos(
    merged: list[tuple[float, int, int]],
    eos_token_ids: set[int],
    offset: int,
    ignore_eos: bool,
) -> tuple[tuple[float, int, int] | None, int]:
    while offset < len(merged):
        candidate = merged[offset]
        offset += 1
        if ignore_eos or candidate[2] not in eos_token_ids:
            return candidate, offset
    return None, offset


def rank_hypotheses(
    hypotheses: list[Hypothesis], length_penalty: float
) -> list[Hypothesis]:
    """Best score first. Ties keep the earlier hypothesis."""

    def key(item: tuple[int, Hypothesis]) -> tuple[float, int]:
        index, hyp = item
        score = beam_score(hyp.cum_logprob, len(hyp.tokens), length_penalty)
        return (-score, index)

    return [hyp for _, hyp in sorted(enumerate(hypotheses), key=key)]
