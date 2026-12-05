# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device beam selection for engine beam search.

The CPU ``select_beams`` path stays the reference. This module runs the same
CTranslate2 step on a tensor so the worker can do it before the async output
copy. Only the chosen tokens, parents, and scores come back to the scheduler.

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

    The device step launches hundreds of small kernels and is slower than
    ``select_beams`` on the host, so the CPU path stays the default.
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
    group_count, parents, cols = token_ids.shape
    device = token_ids.device
    if group_count == 0 or max_width < 1 or cols == 0 or parents == 0:
        empty = _empty(group_count, max(max_width, 1), device)
        empty.group_ids = []
        return empty

    if parents > 1:
        # The first expansion uses only parent 0. A boolean index would sync.
        parent_cols = torch.arange(parents, device=device).unsqueeze(0)
        first_step = (generated_before == 0).unsqueeze(1)
        parent_valid = parent_valid & ~(first_step & (parent_cols > 0))

    scores = logprobs.to(torch.float64)
    cums = parent_cum.to(torch.float64)
    finite = torch.isfinite(scores) & parent_valid.unsqueeze(-1)
    same = token_ids.unsqueeze(-1) == token_ids.unsqueeze(-2)
    index = torch.arange(cols, device=device)
    earlier = index.view(cols, 1) < index.view(1, cols)
    duplicate = (same & earlier.view(1, 1, cols, cols) & finite.unsqueeze(-1)).any(
        dim=2
    )
    keep = finite & ~duplicate
    joint = torch.where(keep, cums.unsqueeze(-1) + scores, float("-inf"))

    flat_joint = joint.reshape(group_count, parents * cols)
    flat_parent = (
        torch.arange(parents, device=device)
        .view(1, parents, 1)
        .expand(group_count, parents, cols)
        .reshape(group_count, parents * cols)
    )
    flat_token = token_ids.reshape(group_count, parents * cols)
    order = torch.arange(parents * cols, device=device).expand(group_count, -1)
    order = order.contiguous()
    order = _stable_reorder(flat_token, order, descending=False)
    order = _stable_reorder(flat_parent, order, descending=False)
    order = _stable_reorder(flat_joint, order, descending=True)

    merged = min(parents * cols, max(1, max_width * 2))
    top = order[:, :merged]
    top_joint = flat_joint.gather(1, top)
    top_parent = flat_parent.gather(1, top)
    top_token = flat_token.gather(1, top)
    if top_joint.shape[1] < max_width:
        pad = max_width - top_joint.shape[1]
        top_joint = torch.nn.functional.pad(top_joint, (0, pad), value=float("-inf"))
        top_parent = torch.nn.functional.pad(top_parent, (0, pad))
        top_token = torch.nn.functional.pad(top_token, (0, pad))
    merged = top_joint.shape[1]
    prefix = torch.arange(merged, device=device).unsqueeze(0) < (width * 2).unsqueeze(1)
    valid = torch.isfinite(top_joint) & prefix
    is_eos = (
        (top_token.unsqueeze(-1) == eos_ids.unsqueeze(1)) & eos_valid.unsqueeze(1)
    ).any(dim=-1)
    is_eos = is_eos & ~ignore_eos.unsqueeze(1) & valid
    is_last = (generated_before + 1) >= max_tokens

    live_parent = torch.zeros(group_count, max_width, dtype=torch.long, device=device)
    live_token = torch.zeros(group_count, max_width, dtype=torch.long, device=device)
    live_cum = torch.zeros(group_count, max_width, dtype=torch.float64, device=device)
    live_valid = torch.zeros(group_count, max_width, dtype=torch.bool, device=device)
    fin_parent = torch.zeros(group_count, max_width, dtype=torch.long, device=device)
    fin_token = torch.zeros(group_count, max_width, dtype=torch.long, device=device)
    fin_cum = torch.zeros(group_count, max_width, dtype=torch.float64, device=device)
    fin_valid = torch.zeros(group_count, max_width, dtype=torch.bool, device=device)
    fin_is_stop = torch.zeros(group_count, max_width, dtype=torch.bool, device=device)
    live_count = torch.zeros(group_count, dtype=torch.long, device=device)
    fin_count = torch.zeros(group_count, dtype=torch.long, device=device)
    secondary = width.clone()

    for slot in range(max_width):
        active = (slot < width) & valid[:, slot]
        finish = active & (is_eos[:, slot] | is_last)
        fin_parent = _write_slot(fin_parent, top_parent[:, slot], fin_count, finish)
        fin_token = _write_slot(fin_token, top_token[:, slot], fin_count, finish)
        fin_cum = _write_slot(fin_cum, top_joint[:, slot], fin_count, finish)
        fin_is_stop = _write_slot(fin_is_stop, is_eos[:, slot], fin_count, finish)
        fin_valid = _write_slot(
            fin_valid,
            torch.ones(group_count, dtype=torch.bool, device=device),
            fin_count,
            finish,
        )
        fin_count = fin_count + finish.to(torch.long)

        need = finish & ~is_last
        found = torch.zeros(group_count, dtype=torch.bool, device=device)
        repl_parent = torch.zeros(group_count, dtype=torch.long, device=device)
        repl_token = torch.zeros(group_count, dtype=torch.long, device=device)
        repl_joint = torch.zeros(group_count, dtype=torch.float64, device=device)
        for offset in range(merged):
            at = need & ~found & (secondary == offset)
            usable = at & valid[:, offset] & ~is_eos[:, offset]
            repl_parent = torch.where(usable, top_parent[:, offset], repl_parent)
            repl_token = torch.where(usable, top_token[:, offset], repl_token)
            repl_joint = torch.where(usable, top_joint[:, offset], repl_joint)
            secondary = torch.where(at, secondary + 1, secondary)
            found = found | usable

        keep = active & ~finish
        use_repl = need & found
        write = keep | use_repl
        src_parent = torch.where(use_repl, repl_parent, top_parent[:, slot])
        src_token = torch.where(use_repl, repl_token, top_token[:, slot])
        src_joint = torch.where(use_repl, repl_joint, top_joint[:, slot])
        live_parent = _write_slot(live_parent, src_parent, live_count, write)
        live_token = _write_slot(live_token, src_token, live_count, write)
        live_cum = _write_slot(live_cum, src_joint, live_count, write)
        live_valid = _write_slot(
            live_valid,
            torch.ones(group_count, dtype=torch.bool, device=device),
            live_count,
            write,
        )
        live_count = live_count + write.to(torch.long)

    finite_patience = torch.isfinite(patience)
    rounded = torch.round(width.to(torch.float64) * patience.to(torch.float64))
    threshold = torch.where(
        finite_patience,
        rounded.to(torch.long),
        torch.full_like(width, 1 << 30),
    )
    stop = is_last | ((existing_finished + fin_count) >= threshold)
    live_valid = live_valid & ~stop.unsqueeze(1)
    return BeamSelectGpu(
        [],
        live_parent,
        live_token,
        live_cum,
        live_valid,
        fin_parent,
        fin_token,
        fin_cum,
        fin_valid,
        fin_is_stop,
        stop,
        [],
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

    src = torch.zeros(group_count, parents, dtype=torch.long)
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
    src_d = _h2d(src, device, pin)
    valid_d = _h2d(parent_valid, device, pin)
    cum_d = _h2d(parent_cum, device, pin)
    safe = src_d.clamp(min=0)
    gathered_ids = token_ids[safe]
    gathered_lp = logprobs[safe]
    gathered_lp = gathered_lp.masked_fill(~valid_d.unsqueeze(-1), float("-inf"))
    selected = select_beam_batch(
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


def _h2d(tensor: torch.Tensor, device: torch.device, pin: bool) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if pin and not tensor.is_pinned():
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=pin)


def _stable_reorder(
    values: torch.Tensor, order: torch.Tensor, *, descending: bool
) -> torch.Tensor:
    gathered = values.gather(1, order)
    perm = gathered.argsort(dim=1, descending=descending, stable=True)
    return order.gather(1, perm)


def _write_slot(
    dest: torch.Tensor,
    value: torch.Tensor,
    count: torch.Tensor,
    do: torch.Tensor,
) -> torch.Tensor:
    width = dest.shape[1]
    slot = count.unsqueeze(1) == torch.arange(width, device=dest.device)
    take = do.unsqueeze(1) & slot & (count.unsqueeze(1) < width)
    return torch.where(take, value.unsqueeze(1), dest)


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
