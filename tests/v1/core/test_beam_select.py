# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CTranslate2 beam selection against a small independent reference."""

import math
import random

import pytest

from vllm.v1.core.sched.beam import (
    Hypothesis,
    beam_score,
    rank_hypotheses,
    select_beams,
)

EOS = 0


def _reference(
    per_beam_logprobs,
    parent_tokens,
    parent_cum_logprobs,
    *,
    beam_width,
    eos_token_ids,
    generated_before,
    max_tokens,
    patience,
    existing_finished,
    ignore_eos=False,
):
    """One beam step written out as candidate expansion, not as a copy of
    ``select_beams``."""
    rows = per_beam_logprobs[:1] if generated_before == 0 else per_beam_logprobs
    expanded = []
    for parent_index, pairs in enumerate(rows):
        first_logprob: dict[int, float] = {}
        for token_id, logprob in pairs:
            if token_id in first_logprob or not math.isfinite(logprob):
                continue
            first_logprob[token_id] = logprob
        for token_id, logprob in first_logprob.items():
            expanded.append(
                (
                    parent_cum_logprobs[parent_index] + logprob,
                    parent_index,
                    token_id,
                )
            )
    expanded.sort(key=lambda item: (-item[0], item[1], item[2]))
    expanded = expanded[: beam_width * 2]

    live = []
    finished = []
    cursor = beam_width
    last_step = generated_before + 1 >= max_tokens
    for cum, parent_index, token_id in expanded[:beam_width]:
        is_eos = token_id in eos_token_ids and not ignore_eos
        if is_eos or last_step:
            finished.append(
                Hypothesis(
                    tokens=parent_tokens[parent_index] + [token_id],
                    cum_logprob=cum,
                    finish_reason="stop" if is_eos else "length",
                )
            )
            if not last_step:
                while cursor < len(expanded):
                    repl = expanded[cursor]
                    cursor += 1
                    if ignore_eos or repl[2] not in eos_token_ids:
                        live.append(
                            (
                                parent_tokens[repl[1]] + [repl[2]],
                                repl[0],
                                repl[1],
                            )
                        )
                        break
        else:
            live.append((parent_tokens[parent_index] + [token_id], cum, parent_index))

    limit = round(beam_width * patience) if math.isfinite(patience) else None
    stop = last_step or (
        limit is not None and existing_finished + len(finished) >= limit
    )
    if stop:
        live = []
    return live, finished, stop


def _assert_same(result, live, finished, stop):
    assert result.stop is stop
    assert [(c.tokens, c.cum_logprob, c.parent_index) for c in result.live] == live
    assert [(h.tokens, h.cum_logprob, h.finish_reason) for h in result.finished] == [
        (h.tokens, h.cum_logprob, h.finish_reason) for h in finished
    ]


def test_first_step_ignores_every_parent_but_the_first():
    result = select_beams(
        [[(1, -0.1), (2, -0.5), (EOS, -1.0)], [(3, -0.01)]],
        [[], []],
        [0.0, 0.0],
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=0,
        max_tokens=5,
        patience=1.0,
        existing_finished=0,
    )
    assert [choice.tokens for choice in result.live] == [[1], [2]]
    assert result.finished == []
    assert result.stop is False


def test_two_eos_slots_take_different_replacements_then_stop():
    # Joint order: EOS@0 -0.1, EOS@1 -0.2, token 6 -0.8, token 5 -0.9.
    # Patience 1 with width 2 stops at two hypotheses and drops the
    # replacements that would have refilled the live slots.
    result = select_beams(
        [[(EOS, -0.1), (4, -1.0)], [(EOS, -0.2), (5, -0.9), (6, -0.8)]],
        [[10], [20]],
        [0.0, 0.0],
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=1,
        max_tokens=5,
        patience=1.0,
        existing_finished=0,
    )
    assert result.stop is True
    assert result.live == []
    assert [hyp.tokens for hyp in result.finished] == [[10, EOS], [20, EOS]]
    assert [hyp.finish_reason for hyp in result.finished] == ["stop", "stop"]


def test_one_eos_is_refilled_and_search_continues():
    result = select_beams(
        [[(EOS, -0.1), (5, -0.4)], [(6, -0.2), (7, -0.3)]],
        [[10], [20]],
        [0.0, 0.0],
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=1,
        max_tokens=5,
        patience=1.0,
        existing_finished=0,
    )
    assert result.stop is False
    assert [choice.tokens for choice in result.live] == [[20, 7], [20, 6]]
    assert [hyp.tokens for hyp in result.finished] == [[10, EOS]]


def test_last_step_finishes_without_an_eos():
    result = select_beams(
        [[(1, -0.2), (2, -0.4)], [(3, -0.3), (EOS, -0.1)]],
        [[8], [9]],
        [-1.0, -1.0],
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=4,
        max_tokens=5,
        patience=5.0,
        existing_finished=0,
    )
    assert result.stop is True
    assert result.live == []
    # -1 + -0.1 = -1.1 (EOS on beam 1) beats -1 + -0.2 = -1.2 (token 1).
    assert [hyp.tokens for hyp in result.finished] == [[9, EOS], [8, 1]]
    assert [hyp.finish_reason for hyp in result.finished] == ["stop", "length"]


def test_infinite_patience_does_not_stop_early():
    result = select_beams(
        [[(EOS, -0.1)], [(EOS, -0.2)]],
        [[1], [2]],
        [0.0, 0.0],
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=1,
        max_tokens=5,
        patience=math.inf,
        existing_finished=0,
    )
    assert result.stop is False
    assert len(result.finished) == 2
    assert result.live == []


def test_length_penalty_breaks_ties_by_length():
    short = Hypothesis(tokens=[EOS], cum_logprob=-0.2, finish_reason="stop")
    long = Hypothesis(tokens=[1, 2, EOS], cum_logprob=-0.3, finish_reason="stop")
    # penalty 1: -0.3/3 = -0.1 beats -0.2/1.
    assert rank_hypotheses([short, long], 1.0) == [long, short]
    # penalty 0: both divide by 1, so the better joint logprob wins.
    assert rank_hypotheses([short, long], 0.0) == [short, long]
    assert beam_score(-0.3, 3, 1.0) == pytest.approx(-0.1)


def _device_matches_cpu(rows, parents, cums, **kwargs) -> None:
    import torch

    from vllm.v1.core.sched.beam_select import (
        BeamSelectGroupPlan,
        BeamSelectPlan,
        select_plan_on_device,
    )

    width = kwargs["beam_width"]
    eos = tuple(sorted(kwargs["eos_token_ids"]))
    slots = tuple(f"p{i}" for i in range(len(rows)))
    plan = BeamSelectPlan(
        (
            BeamSelectGroupPlan(
                request_id="group",
                width=width,
                generated_before=kwargs["generated_before"],
                max_tokens=kwargs["max_tokens"],
                patience=kwargs["patience"],
                existing_finished=kwargs["existing_finished"],
                ignore_eos=kwargs.get("ignore_eos", False),
                eos_token_ids=eos,
                slots=slots,
                cum_logprobs=tuple(cums),
            ),
        )
    )
    cols = max(len(row) for row in rows)
    token_ids = torch.zeros(len(rows), cols, dtype=torch.long)
    logprobs = torch.full((len(rows), cols), float("-inf"))
    for index, row in enumerate(rows):
        for col, (token, score) in enumerate(row):
            token_ids[index, col] = token
            logprobs[index, col] = score
    selected = select_plan_on_device(plan, token_ids, logprobs, list(slots))
    assert selected is not None
    step = selected.to_results()["group"].to_step(parents)
    cpu = select_beams(rows, parents, cums, **kwargs)
    assert step.stop is cpu.stop
    assert [(c.tokens, c.parent_index) for c in step.live] == [
        (c.tokens, c.parent_index) for c in cpu.live
    ]
    assert [c.cum_logprob for c in step.live] == pytest.approx(
        [c.cum_logprob for c in cpu.live]
    )
    assert [(h.tokens, h.finish_reason) for h in step.finished] == [
        (h.tokens, h.finish_reason) for h in cpu.finished
    ]
    assert [h.cum_logprob for h in step.finished] == pytest.approx(
        [h.cum_logprob for h in cpu.finished]
    )


def test_device_selection_matches_cpu_on_the_hand_cases():
    cases = [
        (
            [[(1, -0.1), (2, -0.5), (EOS, -1.0)], [(3, -0.01)]],
            [[], []],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=0,
                max_tokens=5,
                patience=1.0,
                existing_finished=0,
            ),
        ),
        (
            [[(EOS, -0.1), (4, -1.0)], [(EOS, -0.2), (5, -0.9), (6, -0.8)]],
            [[10], [20]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=5,
                patience=1.0,
                existing_finished=0,
            ),
        ),
        (
            [[(EOS, -0.1), (5, -0.4)], [(6, -0.2), (7, -0.3)]],
            [[10], [20]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=5,
                patience=1.0,
                existing_finished=0,
            ),
        ),
        (
            [[(1, -0.2), (2, -0.4)], [(3, -0.3), (EOS, -0.1)]],
            [[8], [9]],
            [-1.0, -1.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=4,
                max_tokens=5,
                patience=5.0,
                existing_finished=0,
            ),
        ),
        (
            [[(EOS, -0.1)], [(EOS, -0.2)]],
            [[1], [2]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=5,
                patience=math.inf,
                existing_finished=0,
            ),
        ),
        (
            [[(1, -0.5), (1, -0.1), (2, -0.5)], [(3, -0.5), (4, -0.4)]],
            [[8], [9]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=8,
                patience=1.0,
                existing_finished=0,
            ),
        ),
    ]
    for rows, parents, cums, kwargs in cases:
        _device_matches_cpu(rows, parents, cums, **kwargs)


def test_fused_kernel_matches_cpu_on_random_logprobs(monkeypatch):
    """The Triton step matches ``select_beams`` on ties, EOS, and random rows.

    ``TRITON_INTERPRET`` runs the kernel on this CPU. Scores are float64, so
    the joint logprob has to match exactly, not just the chosen tokens.
    """
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    cases = [
        (
            [[(4, -0.25), (EOS, -1.0)], [(2, -0.25), (8, -0.25)]],
            [[1], [2]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=6,
                patience=2.0,
                existing_finished=0,
            ),
        ),
        (
            [[(EOS, -0.2), (3, -0.2)], [(1, -0.2), (EOS, -0.5)]],
            [[1], [2]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=6,
                patience=2.0,
                existing_finished=0,
            ),
        ),
        (
            [[(1, float("-inf")), (1, -0.2), (2, -0.3)]],
            [[9]],
            [0.0],
            dict(
                beam_width=1,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=4,
                patience=0.5,
                existing_finished=0,
            ),
        ),
        (
            [[(EOS, -0.1), (5, -0.4)], [(6, -0.2), (7, -0.3)]],
            [[10], [20]],
            [0.0, 0.0],
            dict(
                beam_width=2,
                eos_token_ids={EOS},
                generated_before=1,
                max_tokens=5,
                patience=1.5,
                existing_finished=0,
                ignore_eos=True,
            ),
        ),
    ]
    for rows, parents, cums, kwargs in cases:
        _fused_matches_cpu(rows, parents, cums, **kwargs)

    rng = random.Random(2)
    for _ in range(24):
        width = rng.randint(1, 4)
        n_parents = 1 if rng.random() < 0.5 else width
        generated_before = rng.randint(0, 6)
        if generated_before == 0:
            n_parents = 1
        vocab = rng.randint(3, 8)
        rows = []
        for _parent in range(n_parents):
            tokens = rng.sample(range(vocab), k=min(vocab, rng.randint(1, vocab)))
            pairs = [(token, rng.uniform(-3.0, 0.0)) for token in tokens]
            if pairs and rng.random() < 0.5:
                pairs.append((pairs[0][0], pairs[0][1]))
            if rng.random() < 0.4:
                pairs.append((EOS, rng.uniform(-2.0, 0.0)))
            if rng.random() < 0.2:
                pairs.append((rng.randrange(vocab), float("nan")))
            rows.append(pairs)
        parents = [[rng.randint(1, 5) for _ in range(generated_before)] for _ in rows]
        cums = [rng.uniform(-2.0, 0.0) for _ in rows]
        if len(rows) > 1 and rows[0] and rows[1]:
            rows[1][0] = (rows[1][0][0], rows[0][0][1] + cums[0] - cums[1])
        kwargs = dict(
            beam_width=width,
            eos_token_ids={EOS},
            generated_before=generated_before,
            max_tokens=generated_before + rng.randint(1, 4),
            patience=rng.choice([0.5, 1.0, 1.5, math.inf]),
            existing_finished=rng.randint(0, width),
            ignore_eos=rng.random() < 0.2,
        )
        _fused_matches_cpu(rows, parents, cums, **kwargs)


def _fused_matches_cpu(rows, parents, cums, **kwargs) -> None:
    import torch

    from vllm.v1.core.sched.beam_select import (
        BeamSelectGroupPlan,
        BeamSelectPlan,
        select_plan_on_device,
    )

    width = kwargs["beam_width"]
    slots = tuple(f"p{i}" for i in range(len(rows)))
    plan = BeamSelectPlan(
        (
            BeamSelectGroupPlan(
                request_id="group",
                width=width,
                generated_before=kwargs["generated_before"],
                max_tokens=kwargs["max_tokens"],
                patience=kwargs["patience"],
                existing_finished=kwargs["existing_finished"],
                ignore_eos=kwargs.get("ignore_eos", False),
                eos_token_ids=tuple(sorted(kwargs["eos_token_ids"])),
                slots=slots,
                cum_logprobs=tuple(cums),
            ),
        )
    )
    cols = max(len(row) for row in rows)
    token_ids = torch.zeros(len(rows), cols, dtype=torch.long)
    logprobs = torch.full((len(rows), cols), float("-inf"), dtype=torch.float64)
    for index, row in enumerate(rows):
        for col, (token, score) in enumerate(row):
            token_ids[index, col] = token
            logprobs[index, col] = score
    selected = select_plan_on_device(plan, token_ids, logprobs, list(slots))
    assert selected is not None
    step = selected.to_results()["group"].to_step(parents)
    cpu = select_beams(rows, parents, cums, **kwargs)
    assert step.stop is cpu.stop
    assert [(c.tokens, c.parent_index, c.cum_logprob) for c in step.live] == [
        (c.tokens, c.parent_index, c.cum_logprob) for c in cpu.live
    ]
    assert [(h.tokens, h.finish_reason, h.cum_logprob) for h in step.finished] == [
        (h.tokens, h.finish_reason, h.cum_logprob) for h in cpu.finished
    ]


def test_device_selection_matches_cpu_on_random_steps():
    rng = random.Random(1)
    for _ in range(80):
        width = rng.randint(1, 4)
        n_parents = 1 if rng.random() < 0.5 else width
        generated_before = rng.randint(0, 6)
        if generated_before == 0:
            n_parents = 1
        vocab = rng.randint(3, 8)
        rows = []
        for _parent in range(n_parents):
            tokens = rng.sample(range(vocab), k=min(vocab, rng.randint(1, vocab)))
            pairs = [(token, rng.uniform(-3.0, 0.0)) for token in tokens]
            if rng.random() < 0.3 and pairs:
                pairs.append((pairs[0][0], rng.uniform(-3.0, 0.0)))
            if rng.random() < 0.2:
                pairs.append((rng.randrange(vocab), float("-inf")))
            rows.append(pairs)
        parents = [[rng.randint(1, 5) for _ in range(generated_before)] for _ in rows]
        cums = [rng.uniform(-2.0, 0.0) for _ in rows]
        kwargs = dict(
            beam_width=width,
            eos_token_ids={EOS},
            generated_before=generated_before,
            max_tokens=generated_before + rng.randint(1, 4),
            patience=rng.choice([1.0, 1.5, math.inf]),
            existing_finished=rng.randint(0, width),
            ignore_eos=rng.random() < 0.2,
        )
        _device_matches_cpu(rows, parents, cums, **kwargs)


def test_length_penalty_one_ranking_is_unchanged_by_device_steps():
    # The device step ranks by joint logprob. Length penalty 1 is applied
    # once, when the search stops, by the CPU ranker.
    rows = [[(1, -0.2), (EOS, -0.5)], [(EOS, -0.1), (2, -0.4)]]
    parents = [[7], [8, 9]]
    cums = [0.0, 0.0]
    kwargs = dict(
        beam_width=2,
        eos_token_ids={EOS},
        generated_before=1,
        max_tokens=4,
        patience=1.0,
        existing_finished=0,
    )
    _device_matches_cpu(rows, parents, cums, **kwargs)
    cpu = select_beams(rows, parents, cums, **kwargs)
    ranked = rank_hypotheses(cpu.finished, 1.0)
    assert [hyp.tokens for hyp in ranked]
    assert beam_score(ranked[0].cum_logprob, len(ranked[0].tokens), 1.0) >= beam_score(
        ranked[-1].cum_logprob, len(ranked[-1].tokens), 1.0
    )


def test_random_steps_match_the_reference():
    rng = random.Random(0)
    for _ in range(200):
        width = rng.randint(1, 4)
        n_parents = 1 if rng.random() < 0.5 else width
        generated_before = rng.randint(0, 6)
        if n_parents == 1 and rng.random() < 0.5:
            generated_before = 0
        if generated_before == 0:
            n_parents = 1
        vocab = rng.randint(3, 8)
        rows = []
        for _parent in range(n_parents):
            tokens = rng.sample(range(vocab), k=min(vocab, rng.randint(1, vocab)))
            rows.append([(token, rng.uniform(-3.0, 0.0)) for token in tokens])
        parents = [[rng.randint(1, 5) for _ in range(generated_before)] for _ in rows]
        cums = [rng.uniform(-2.0, 0.0) for _ in rows]
        kwargs = dict(
            beam_width=width,
            eos_token_ids={EOS},
            generated_before=generated_before,
            max_tokens=generated_before + rng.randint(1, 4),
            patience=rng.choice([1.0, 1.5, math.inf]),
            existing_finished=rng.randint(0, width),
            ignore_eos=rng.random() < 0.2,
        )
        result = select_beams(rows, parents, cums, **kwargs)
        live, finished, stop = _reference(rows, parents, cums, **kwargs)
        _assert_same(result, live, finished, stop)
