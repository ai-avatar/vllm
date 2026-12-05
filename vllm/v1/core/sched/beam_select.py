# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device beam selection for engine beam search.

The CPU ``select_beams`` path stays the reference and the default. With
``VLLM_BEAM_GPU_SELECT=1`` the worker runs the same step in one Triton
kernel, then copies the chosen tokens back on the async stream.

Length penalty is applied once, when the search stops, by ``rank_hypotheses``
on the CPU. The per-step score is the joint logprob, matching ``select_beams``.
Patience uses Python's half-to-even ``round``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from vllm.v1.core.sched.beam import BeamChoice, BeamStepResult, Hypothesis


def beam_gpu_select_enabled() -> bool:
    """Off unless ``VLLM_BEAM_GPU_SELECT`` is 1/true/on.

    The device step is one fused kernel. It stays off until an A100 run
    shows it is faster than ``select_beams`` at low concurrency.
    """
    raw = os.environ.get("VLLM_BEAM_GPU_SELECT", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BeamSelectGroupPlan:
    """One group scheduled in this step, parents in slot order."""

    request_id: str
    width: int
    generated_before: int
    max_tokens: int
    patience: float
    existing_finished: int
    ignore_eos: bool
    eos_token_ids: tuple[int, ...]
    slots: tuple[str, ...]
    cum_logprobs: tuple[float, ...]
    generation: int = 0


@dataclass(frozen=True)
class BeamSelectPlan:
    groups: tuple[BeamSelectGroupPlan, ...]


@dataclass
class DeviceBeamChoice:
    parent_index: int
    token_id: int
    cum_logprob: float


@dataclass
class DeviceBeamFinished:
    parent_index: int
    token_id: int
    cum_logprob: float
    finish_reason: str


@dataclass
class DeviceBeamStep:
    live: list[DeviceBeamChoice]
    finished: list[DeviceBeamFinished]
    stop: bool
    generation: int = 0

    def to_step(self, parent_tokens: list[list[int]]) -> BeamStepResult | None:
        """Append the chosen token onto the parent text the scheduler holds.

        Returns None when a parent index is outside the group. That is a
        stale step, and applying it would raise.
        """
        width = len(parent_tokens)
        chosen = (*self.finished, *self.live)
        if any(item.parent_index < 0 or item.parent_index >= width for item in chosen):
            return None
        result = BeamStepResult(stop=self.stop)
        for item in self.finished:
            result.finished.append(
                Hypothesis(
                    tokens=list(parent_tokens[item.parent_index]) + [item.token_id],
                    cum_logprob=item.cum_logprob,
                    finish_reason=item.finish_reason,
                )
            )
        if self.stop:
            return result
        for item in self.live:
            result.live.append(
                BeamChoice(
                    tokens=list(parent_tokens[item.parent_index]) + [item.token_id],
                    cum_logprob=item.cum_logprob,
                    parent_index=item.parent_index,
                )
            )
        return result


@dataclass
class BeamSelectGpu:
    """Small device tensors. Copied back on the async stream."""

    group_ids: list[str]
    live_parent: torch.Tensor
    live_token: torch.Tensor
    live_cum: torch.Tensor
    live_valid: torch.Tensor
    fin_parent: torch.Tensor
    fin_token: torch.Tensor
    fin_cum: torch.Tensor
    fin_valid: torch.Tensor
    fin_is_stop: torch.Tensor
    stop: torch.Tensor
    generations: list[int]

    def to_cpu_nonblocking(self) -> BeamSelectGpu:
        def copy(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.device.type == "cpu":
                return tensor
            return tensor.to("cpu", non_blocking=True)

        return BeamSelectGpu(
            self.group_ids,
            copy(self.live_parent),
            copy(self.live_token),
            copy(self.live_cum),
            copy(self.live_valid),
            copy(self.fin_parent),
            copy(self.fin_token),
            copy(self.fin_cum),
            copy(self.fin_valid),
            copy(self.fin_is_stop),
            copy(self.stop),
            list(self.generations),
        )

    def to_results(self) -> dict[str, DeviceBeamStep]:
        """CPU tensors to per-request steps. Call after the copy finishes."""
        live_parent = self.live_parent.tolist()
        live_token = self.live_token.tolist()
        live_cum = self.live_cum.tolist()
        live_valid = self.live_valid.tolist()
        fin_parent = self.fin_parent.tolist()
        fin_token = self.fin_token.tolist()
        fin_cum = self.fin_cum.tolist()
        fin_valid = self.fin_valid.tolist()
        fin_is_stop = self.fin_is_stop.tolist()
        stop = self.stop.tolist()
        out: dict[str, DeviceBeamStep] = {}
        for group, group_id in enumerate(self.group_ids):
            generation = self.generations[group] if group < len(self.generations) else 0
            live: list[DeviceBeamChoice] = []
            finished: list[DeviceBeamFinished] = []
            for parent, token, cum, valid in zip(
                live_parent[group],
                live_token[group],
                live_cum[group],
                live_valid[group],
            ):
                if valid:
                    live.append(DeviceBeamChoice(int(parent), int(token), float(cum)))
            for parent, token, cum, valid, is_stop in zip(
                fin_parent[group],
                fin_token[group],
                fin_cum[group],
                fin_valid[group],
                fin_is_stop[group],
            ):
                if valid:
                    finished.append(
                        DeviceBeamFinished(
                            int(parent),
                            int(token),
                            float(cum),
                            "stop" if is_stop else "length",
                        )
                    )
            out[group_id] = DeviceBeamStep(
                live=live,
                finished=finished,
                stop=bool(stop[group]),
                generation=generation,
            )
        return out


def _use_fused_kernel(device: torch.device) -> bool:
    """CUDA uses the fused kernel. ``TRITON_INTERPRET=1`` runs it on CPU."""
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return True
    return device.type == "cuda"


def select_beam_batch(
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    parent_valid: torch.Tensor,
    parent_cum: torch.Tensor,
    width: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_valid: torch.Tensor,
    generated_before: torch.Tensor,
    max_tokens: torch.Tensor,
    patience: torch.Tensor,
    existing_finished: torch.Tensor,
    ignore_eos: torch.Tensor,
    *,
    max_width: int,
) -> BeamSelectGpu:
    """One CTranslate2 step for every group. ``max_width`` avoids a device sync."""
    if _use_fused_kernel(token_ids.device):
        return _select_fused_local(
            token_ids,
            logprobs,
            parent_valid,
            parent_cum,
            width,
            eos_ids,
            eos_valid,
            generated_before,
            max_tokens,
            patience,
            existing_finished,
            ignore_eos,
            max_width=max_width,
        )
    return _select_reference(
        token_ids,
        logprobs,
        parent_valid,
        parent_cum,
        width,
        eos_ids,
        eos_valid,
        generated_before,
        max_tokens,
        patience,
        existing_finished,
        ignore_eos,
        max_width=max_width,
    )


def select_plan_on_device(
    plan: BeamSelectPlan,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    req_ids: list[str],
) -> BeamSelectGpu | None:
    """Gather this step's beam rows and select. ``None`` leaves the CPU path."""
    if not plan.groups:
        return None
    if (
        token_ids.ndim != 2
        or token_ids.shape[0] != len(req_ids)
        or token_ids.shape[1] == 0
    ):
        return None
    req_index = {req_id: index for index, req_id in enumerate(req_ids)}
    groups = [
        group
        for group in plan.groups
        if group.slots and all(slot in req_index for slot in group.slots)
    ]
    if not groups:
        return None
    device = token_ids.device
    group_count = len(groups)
    parents = max(len(group.slots) for group in groups)
    max_width = max(group.width for group in groups)
    eos_count = max((len(group.eos_token_ids) for group in groups), default=1)
    eos_count = max(eos_count, 1)

    src = torch.full((group_count, parents), -1, dtype=torch.long)
    parent_valid = torch.zeros(group_count, parents, dtype=torch.bool)
    parent_cum = torch.zeros(group_count, parents, dtype=torch.float64)
    width = torch.zeros(group_count, dtype=torch.long)
    eos_ids = torch.zeros(group_count, eos_count, dtype=torch.long)
    eos_ok = torch.zeros(group_count, eos_count, dtype=torch.bool)
    generated_before = torch.zeros(group_count, dtype=torch.long)
    max_tokens = torch.ones(group_count, dtype=torch.long)
    patience = torch.ones(group_count, dtype=torch.float64)
    existing = torch.zeros(group_count, dtype=torch.long)
    ignore = torch.zeros(group_count, dtype=torch.bool)
    for group_index, group in enumerate(groups):
        width[group_index] = group.width
        generated_before[group_index] = group.generated_before
        max_tokens[group_index] = group.max_tokens
        patience[group_index] = (
            group.patience if math.isfinite(group.patience) else math.inf
        )
        existing[group_index] = group.existing_finished
        ignore[group_index] = group.ignore_eos
        for eos_index, eos in enumerate(group.eos_token_ids):
            eos_ids[group_index, eos_index] = eos
            eos_ok[group_index, eos_index] = True
        for parent_index, slot in enumerate(group.slots):
            src[group_index, parent_index] = req_index[slot]
            parent_valid[group_index, parent_index] = True
            parent_cum[group_index, parent_index] = group.cum_logprobs[parent_index]

    pin = device.type == "cuda"
    if _use_fused_kernel(device):
        from vllm.v1.core.sched.beam_select_triton import launch_fused_beam_select

        selected = launch_fused_beam_select(
            token_ids,
            logprobs,
            _h2d(src.to(torch.int32), device, pin),
            _h2d(parent_cum, device, pin),
            _h2d(width.to(torch.int32), device, pin),
            _h2d(eos_ids, device, pin),
            _h2d(eos_ok.to(torch.int32), device, pin),
            _h2d(generated_before.to(torch.int32), device, pin),
            _h2d(max_tokens.to(torch.int32), device, pin),
            _h2d(patience, device, pin),
            _h2d(existing.to(torch.int32), device, pin),
            _h2d(ignore.to(torch.int32), device, pin),
            max_width=max_width,
        )
    else:
        src_d = _h2d(src, device, pin)
        valid_d = _h2d(parent_valid, device, pin)
        cum_d = _h2d(parent_cum, device, pin)
        safe = src_d.clamp(min=0)
        gathered_ids = token_ids[safe]
        gathered_lp = logprobs[safe]
        gathered_lp = gathered_lp.masked_fill(~valid_d.unsqueeze(-1), float("-inf"))
        selected = _select_reference(
            gathered_ids,
            gathered_lp,
            valid_d,
            cum_d,
            _h2d(width, device, pin),
            _h2d(eos_ids, device, pin),
            _h2d(eos_ok, device, pin),
            _h2d(generated_before, device, pin),
            _h2d(max_tokens, device, pin),
            _h2d(patience, device, pin),
            _h2d(existing, device, pin),
            _h2d(ignore, device, pin),
            max_width=max_width,
        )
    selected.group_ids = [group.request_id for group in groups]
    selected.generations = [group.generation for group in groups]
    return selected


def _select_fused_local(
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    parent_valid: torch.Tensor,
    parent_cum: torch.Tensor,
    width: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_valid: torch.Tensor,
    generated_before: torch.Tensor,
    max_tokens: torch.Tensor,
    patience: torch.Tensor,
    existing_finished: torch.Tensor,
    ignore_eos: torch.Tensor,
    *,
    max_width: int,
) -> BeamSelectGpu:
    """Fused step for an already gathered ``[groups, parents, cols]`` table."""
    from vllm.v1.core.sched.beam_select_triton import launch_fused_beam_select

    group_count, parents, _cols = token_ids.shape
    device = token_ids.device
    rows = torch.arange(group_count * parents, device=device, dtype=torch.int32)
    src = rows.reshape(group_count, parents)
    src = src.masked_fill(~parent_valid.to(device), -1)
    return launch_fused_beam_select(
        token_ids.reshape(group_count * parents, -1),
        logprobs.reshape(group_count * parents, -1),
        src,
        parent_cum,
        width.to(torch.int32),
        eos_ids,
        eos_valid.to(torch.int32),
        generated_before.to(torch.int32),
        max_tokens.to(torch.int32),
        patience.to(torch.float64),
        existing_finished.to(torch.int32),
        ignore_eos.to(torch.int32),
        max_width=max_width,
    )


def _select_reference(
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    parent_valid: torch.Tensor,
    parent_cum: torch.Tensor,
    width: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_valid: torch.Tensor,
    generated_before: torch.Tensor,
    max_tokens: torch.Tensor,
    patience: torch.Tensor,
    existing_finished: torch.Tensor,
    ignore_eos: torch.Tensor,
    *,
    max_width: int,
) -> BeamSelectGpu:
    """Host ``select_beams``, one group at a time. No GPU launches."""
    from vllm.v1.core.sched.beam import select_beams

    group_count = token_ids.shape[0]
    parents = token_ids.shape[1] if token_ids.ndim == 3 else 0
    cols = token_ids.shape[-1] if token_ids.ndim == 3 else 0
    device = token_ids.device
    if group_count == 0 or max_width < 1 or cols == 0 or parents == 0:
        empty = _empty(group_count, max(max_width, 1), device)
        empty.group_ids = []
        return empty

    ids = token_ids.detach().to("cpu").tolist()
    scores = logprobs.detach().to("cpu").tolist()
    valid = parent_valid.detach().to("cpu").tolist()
    cums = parent_cum.detach().to("cpu").tolist()
    widths = [int(item) for item in width.detach().to("cpu").tolist()]
    eos = eos_ids.detach().to("cpu").tolist()
    eos_ok = eos_valid.detach().to("cpu").tolist()
    before = [int(item) for item in generated_before.detach().to("cpu").tolist()]
    limits = [int(item) for item in max_tokens.detach().to("cpu").tolist()]
    waits = patience.detach().to("cpu").tolist()
    have = [int(item) for item in existing_finished.detach().to("cpu").tolist()]
    skip_eos = [bool(item) for item in ignore_eos.detach().to("cpu").tolist()]

    live_parent = torch.zeros(group_count, max_width, dtype=torch.long)
    live_token = torch.zeros(group_count, max_width, dtype=torch.long)
    live_cum = torch.zeros(group_count, max_width, dtype=torch.float64)
    live_ok = torch.zeros(group_count, max_width, dtype=torch.bool)
    fin_parent = torch.zeros(group_count, max_width, dtype=torch.long)
    fin_token = torch.zeros(group_count, max_width, dtype=torch.long)
    fin_cum = torch.zeros(group_count, max_width, dtype=torch.float64)
    fin_ok = torch.zeros(group_count, max_width, dtype=torch.bool)
    fin_stop = torch.zeros(group_count, max_width, dtype=torch.bool)
    stopped = torch.zeros(group_count, dtype=torch.bool)

    for group in range(group_count):
        rows: list[list[tuple[int, float]]] = []
        row_cums: list[float] = []
        row_tokens: list[list[int]] = []
        for parent in range(parents):
            row_tokens.append([])
            if not valid[group][parent]:
                rows.append([])
                row_cums.append(0.0)
                continue
            pairs = [
                (int(ids[group][parent][col]), float(scores[group][parent][col]))
                for col in range(cols)
            ]
            rows.append(pairs)
            row_cums.append(float(cums[group][parent]))
        eos_set = {
            int(eos[group][index]) for index, ok in enumerate(eos_ok[group]) if ok
        }
        result = select_beams(
            rows,
            row_tokens,
            row_cums,
            beam_width=widths[group],
            eos_token_ids=eos_set,
            generated_before=before[group],
            max_tokens=limits[group],
            patience=float(waits[group]),
            existing_finished=have[group],
            ignore_eos=skip_eos[group],
        )
        for index, choice in enumerate(result.live):
            live_parent[group, index] = choice.parent_index
            live_token[group, index] = choice.tokens[-1]
            live_cum[group, index] = choice.cum_logprob
            live_ok[group, index] = True
        for index, hyp in enumerate(result.finished):
            # Finished hypotheses do not carry a parent index. ``_finished_parents``
            # replays the merge so the device tensor can.
            fin_token[group, index] = hyp.tokens[-1]
            fin_cum[group, index] = hyp.cum_logprob
            fin_stop[group, index] = hyp.finish_reason == "stop"
            fin_ok[group, index] = True
        parents_for_finished = _finished_parents(
            rows,
            row_cums,
            beam_width=widths[group],
            eos_token_ids=eos_set,
            generated_before=before[group],
            max_tokens=limits[group],
            ignore_eos=skip_eos[group],
        )
        for index, parent_index in enumerate(parents_for_finished):
            fin_parent[group, index] = parent_index
        stopped[group] = result.stop

    def move(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device == device:
            return tensor
        return tensor.to(device)

    return BeamSelectGpu(
        [],
        move(live_parent),
        move(live_token),
        move(live_cum),
        move(live_ok),
        move(fin_parent),
        move(fin_token),
        move(fin_cum),
        move(fin_ok),
        move(fin_stop),
        move(stopped),
        [],
    )


def _finished_parents(
    rows: list[list[tuple[int, float]]],
    row_cums: list[float],
    *,
    beam_width: int,
    eos_token_ids: set[int],
    generated_before: int,
    max_tokens: int,
    ignore_eos: bool,
) -> list[int]:
    """Parent slot of each finished hypothesis, in ``select_beams`` order."""
    is_last = generated_before + 1 >= max_tokens
    expanded = rows[:1] if generated_before == 0 else rows
    merged: list[tuple[float, int, int]] = []
    for beam_index, pairs in enumerate(expanded):
        seen: set[int] = set()
        for token_id, logprob in pairs:
            if token_id in seen or not math.isfinite(logprob):
                continue
            seen.add(token_id)
            merged.append((row_cums[beam_index] + logprob, beam_index, token_id))
    merged.sort(key=lambda item: (-item[0], item[1], item[2]))
    merged = merged[: beam_width * 2]
    parents: list[int] = []
    for cum, parent_index, token_id in merged[:beam_width]:
        del cum
        is_eos = token_id in eos_token_ids and not ignore_eos
        if is_eos or is_last:
            parents.append(parent_index)
    return parents


def _h2d(tensor: torch.Tensor, device: torch.device, pin: bool) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if pin and not tensor.is_pinned():
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=pin)


def _empty(group_count: int, width: int, device: torch.device) -> BeamSelectGpu:
    return BeamSelectGpu(
        [],
        torch.zeros(group_count, width, dtype=torch.long, device=device),
        torch.zeros(group_count, width, dtype=torch.long, device=device),
        torch.zeros(group_count, width, dtype=torch.float64, device=device),
        torch.zeros(group_count, width, dtype=torch.bool, device=device),
        torch.zeros(group_count, width, dtype=torch.long, device=device),
        torch.zeros(group_count, width, dtype=torch.long, device=device),
        torch.zeros(group_count, width, dtype=torch.float64, device=device),
        torch.zeros(group_count, width, dtype=torch.bool, device=device),
        torch.zeros(group_count, width, dtype=torch.bool, device=device),
        torch.zeros(group_count, dtype=torch.bool, device=device),
        [],
    )
