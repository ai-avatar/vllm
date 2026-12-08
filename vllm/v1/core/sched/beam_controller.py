# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-level beam search groups.

A request with ``SamplingParams.beam_width`` becomes one group of sibling
sequences. They share the encoder output and cross-attention blocks. Decoder
blocks are shared by reference; only the last partial block is copied when a
beam forks. Each step runs ``select_beams`` (CTranslate2 rules) on the
processed logprobs.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.core.sched.beam import (
    Hypothesis,
    rank_hypotheses,
    select_beams,
)
from vllm.v1.core.sched.beam_select import (
    BeamSelectGroupPlan,
    BeamSelectPlan,
    DeviceBeamStep,
    beam_gpu_select_enabled,
)
from vllm.v1.core.sched.output import BeamReassign
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import LogprobsLists

logger = init_logger(__name__)


@dataclass
class BeamGroup:
    request_id: str
    width: int
    patience: float
    length_penalty: float
    num_return: int
    max_tokens: int
    eos_token_ids: set[int]
    ignore_eos: bool
    include_stop: bool
    client_index: int
    slots: list[str]
    generated: list[list[int]]
    cum_logprobs: list[float]
    finished: list[Hypothesis] = field(default_factory=list)
    pending: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    next_child: int = 0
    # Bumped when the group is requeued or finished. An in-flight device
    # selection from an older generation is dropped instead of applied.
    generation: int = 0


class BeamSearchController:
    """Owns beam groups for one scheduler. Absent unless the impl is engine."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.groups: dict[str, BeamGroup] = {}
        self.req_to_group: dict[str, str] = {}
        self.install_ids: set[str] = set()
        self.pending_reassigns: list[BeamReassign] = []
        self.pending_outputs: list[EngineCoreOutput] = []
        # Block tables moved aside for a fork. Freed on the next update, after
        # the worker has copied the partial blocks.
        self.pending_holds: list[str] = []
        # Scheduler outputs that scheduled beam rows and have not been applied
        # yet. While this is non-empty, beam rows stay on that phase.
        self.inflight_outputs: set[int] = set()
        # Device selection for the step being applied. Empty uses select_beams.
        self._gpu_results: dict[str, DeviceBeamStep] = {}
        # Test-only. None in production, so the fork path does not branch.
        self.fork_policy = _fork_policy_from_env()
        self.fork_policy_events: list[str] = []
        # How many times the preempt test hook has refused a fork.
        self._fork_policy_forced = 0

    def owns(self, req_id: str) -> bool:
        return req_id in self.req_to_group

    def register(self, request: Request) -> None:
        params = request.sampling_params
        if params is None or not params.beam_width or params.beam_width <= 1:
            return
        if request.request_id in self.req_to_group:
            return
        if self.scheduler.num_spec_tokens:
            raise ValueError(
                "Engine beam search does not support speculative decoding."
            )
        if request.structured_output_request is not None:
            raise ValueError("Engine beam search does not support structured outputs.")
        if request.prompt_token_ids is None:
            raise ValueError("Engine beam search does not support prompt embeds.")

        width = params.beam_width
        cap = self.scheduler.vllm_config.model_config.max_logprobs
        need = 2 * width
        if cap >= 0 and need > cap:
            raise ValueError(
                f"beam_width={width} needs {need} logprobs; raise --max-logprobs "
                f"(currently {cap})."
            )
        self._force_score_params(params, need)
        group = BeamGroup(
            request_id=request.request_id,
            width=width,
            patience=params.beam_patience,
            length_penalty=params.length_penalty,
            num_return=max(1, params.beam_num_return),
            max_tokens=request.max_tokens,
            eos_token_ids=set(params.all_stop_token_ids),
            ignore_eos=params.ignore_eos,
            include_stop=params.include_stop_str_in_output,
            client_index=request.client_index,
            slots=[request.request_id],
            generated=[[]],
            cum_logprobs=[0.0],
        )
        self.groups[request.request_id] = group
        self.req_to_group[request.request_id] = request.request_id

    def stash(self, request: Request, row: LogprobsLists | None) -> None:
        group = self.groups[self.req_to_group[request.request_id]]
        group.pending[request.request_id] = _logprob_pairs(row)

    def advance(self, outputs: dict[int, list[EngineCoreOutput]]) -> None:
        self._free_pending_holds()
        for output in self.pending_outputs:
            outputs[self._client_index(output.request_id)].append(output)
        self.pending_outputs.clear()

        for group in list(self.groups.values()):
            has_gpu = group.request_id in self._gpu_results
            missing = any(slot not in group.pending for slot in group.slots)
            if not has_gpu and (not group.slots or missing):
                continue
            try:
                self._step(group, outputs)
            except Exception:
                # A fork that runs out of blocks used to raise out of
                # update_from_output and kill every in-flight request.
                logger.exception(
                    "Beam group %s failed; stopping it so the engine stays up.",
                    group.request_id,
                )
                if group.request_id in self.groups:
                    try:
                        self._error_into(
                            group,
                            outputs,
                            f"Beam group {group.request_id} failed and was stopped.",
                        )
                    except Exception:
                        logger.exception(
                            "Failed to stop beam group %s.", group.request_id
                        )
                        self._forget_group(group.request_id)
        self._gpu_results.clear()

    def set_gpu_results(self, results: dict[str, DeviceBeamStep]) -> None:
        """Install device beam steps whose generation still matches the group."""
        kept: dict[str, DeviceBeamStep] = {}
        for req_id, step in results.items():
            group = self.groups.get(req_id)
            if group is None or step.generation != group.generation:
                continue
            kept[req_id] = step
        self._gpu_results = kept

    def split_processor_errors(
        self, row_errors: dict[str, str]
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Map row failures onto the client request. Other rows stay as-is.

        A beam slot's id is not the id the client is waiting on. The whole
        group fails under the parent id, once.
        """
        grouped: dict[str, str] = {}
        plain: dict[str, str] = {}
        for req_id, message in row_errors.items():
            group_id = self.req_to_group.get(req_id)
            if group_id is None:
                plain[req_id] = message
            else:
                grouped.setdefault(group_id, message)
        return grouped, plain

    def fail_groups(
        self,
        errors: dict[str, str],
        outputs: dict[int, list[EngineCoreOutput]],
    ) -> None:
        """Finish each group with the processor error. Siblings included."""
        for group_id, message in errors.items():
            group = self.groups.get(group_id)
            if group is None:
                continue
            self._gpu_results.pop(group_id, None)
            self._error_into(group, outputs, message)

    def has_gpu_result(self, req_id: str) -> bool:
        group_id = self.req_to_group.get(req_id)
        return group_id is not None and group_id in self._gpu_results

    def plan_select(self, scheduled: dict[str, int]) -> BeamSelectPlan | None:
        """Groups whose rows are all in this step, for device selection."""
        if not beam_gpu_select_enabled():
            return None
        groups: list[BeamSelectGroupPlan] = []
        for group in self.groups.values():
            if not group.slots or any(slot not in scheduled for slot in group.slots):
                continue
            groups.append(
                BeamSelectGroupPlan(
                    request_id=group.request_id,
                    width=group.width,
                    generated_before=len(group.generated[0]) if group.generated else 0,
                    max_tokens=group.max_tokens,
                    patience=group.patience,
                    existing_finished=len(group.finished),
                    ignore_eos=group.ignore_eos,
                    eos_token_ids=tuple(sorted(group.eos_token_ids)),
                    slots=tuple(group.slots),
                    cum_logprobs=tuple(group.cum_logprobs),
                    generation=group.generation,
                )
            )
        if not groups:
            return None
        return BeamSelectPlan(tuple(groups))

    def unscheduled_count(self, req_id: str, scheduled: dict[str, int]) -> int:
        group = self.groups[self.req_to_group[req_id]]
        return sum(1 for slot in group.slots if slot not in scheduled)

    def expand_ids(self, request_ids: list[str]) -> list[str]:
        expanded: list[str] = []
        seen: set[str] = set()
        for req_id in request_ids:
            group_id = self.req_to_group.get(req_id)
            members = (
                self.groups[group_id].slots if group_id in self.groups else [req_id]
            )
            for member in members:
                if member not in seen:
                    seen.add(member)
                    expanded.append(member)
        return expanded

    def outstanding_child_slots(self) -> int:
        """Slots still owed to groups whose parent is already running.

        Siblings are created one or two steps after the parent is admitted.
        Those slots have to stay reserved across ``schedule`` calls, or the
        next call gives them to someone else and the fork aborts empty.
        """
        running = {req.request_id for req in self.scheduler.running}
        total = 0
        for group in self.groups.values():
            if group.request_id not in running:
                continue
            total += max(0, group.width - len(group.slots))
        return total

    def admission(self, req_id: str, num_running: int) -> str:
        """Whether a waiting beam parent may take a running slot.

        ``num_running`` includes parents already running, sibling slots
        reserved by ``outstanding_child_slots``, and siblings reserved for
        parents admitted earlier in this ``schedule`` call.

        Returns ``admit``, ``wait`` (rows are busy; leave it queued), or
        ``reject`` (``beam_width`` can never fit in ``--max-num-seqs``).
        """
        group = self.groups.get(req_id)
        if group is None or len(group.slots) != 1 or req_id != group.request_id:
            return "admit"
        limit = self.scheduler.max_num_running_reqs
        if group.width > limit:
            return "reject"
        if num_running + group.width > limit:
            return "wait"
        return "admit"

    def note_beam_step(self, step_id: int) -> None:
        """Remember a scheduler output that contains beam rows."""
        self.inflight_outputs.add(step_id)

    def complete_beam_step(self, step_id: int) -> None:
        """The output has been applied. Beam rows may run again."""
        self.inflight_outputs.discard(step_id)

    def beam_step_in_flight(self) -> bool:
        return bool(self.inflight_outputs)

    def defer_beam_row(self, req_id: str) -> bool:
        """Skip this running beam row while another beam step is in flight.

        Async scheduling would otherwise run half the groups on each step.
        """
        return bool(self.inflight_outputs) and self.owns(req_id)

    def hold_new_beam(self, req_id: str) -> bool:
        """Keep a new beam parent queued so it joins the current beam phase."""
        return bool(self.inflight_outputs) and req_id in self.groups

    def reserved_child_slots(self, req_id: str) -> int:
        """Running slots a just-admitted parent will need for its siblings."""
        group = self.groups.get(req_id)
        if group is None or len(group.slots) != 1 or req_id != group.request_id:
            return 0
        return group.width - 1

    def reject_unfittable(self, request: Request) -> None:
        """Record a client error for a beam that can never be scheduled."""
        group = self.groups.get(request.request_id)
        width = group.width if group is not None else 0
        limit = self.scheduler.max_num_running_reqs
        self.pending_outputs.append(
            EngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(
                    code="validation_error",
                    message=(
                        f"beam_width={width} does not fit in "
                        f"--max-num-seqs={limit}. Raise --max-num-seqs to at "
                        "least the beam width."
                    ),
                ),
            )
        )
        self._forget_group(request.request_id)

    def drop_finished(self, request_ids: list[str]) -> None:
        """Drop group bookkeeping for requests the scheduler already freed.

        ``finish_requests`` frees KV slots without going through
        ``_release_slots``. Leaving the group registered leaks ``groups`` and
        ``req_to_group`` after the client aborts.
        """
        group_ids: set[str] = set()
        for req_id in request_ids:
            group_id = self.req_to_group.get(req_id)
            if group_id is not None:
                group_ids.add(group_id)
        for group_id in group_ids:
            self._forget_group(group_id)
        finished = set(request_ids)
        still: list[str] = []
        kv = self.scheduler.kv_cache_manager
        for hold in self.pending_holds:
            owner = hold.removesuffix("#hold") if hold.endswith("#hold") else ""
            if owner and owner in finished:
                kv.free_request_id(hold)
            else:
                still.append(hold)
        self.pending_holds = still

    def _invalidate(self, group: BeamGroup) -> None:
        """Drop an in-flight device step and ignore any that arrive later."""
        group.generation += 1
        self._gpu_results.pop(group.request_id, None)

    def _forget_group(self, group_id: str) -> None:
        group = self.groups.pop(group_id, None)
        if group is None:
            self.req_to_group.pop(group_id, None)
            return
        gone = set(group.slots)
        for slot in gone:
            self.req_to_group.pop(slot, None)
        self.install_ids.difference_update(gone)
        self.pending_reassigns = [
            item for item in self.pending_reassigns if item.req_id not in gone
        ]

    def _error_into(
        self,
        group: BeamGroup,
        outputs: dict[int, list[EngineCoreOutput]],
        message: str,
    ) -> None:
        """Stop the group with an error. Never an empty abort."""
        outputs[group.client_index].append(
            EngineCoreOutput(
                request_id=group.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(code="generation_error", message=message),
            )
        )
        self._invalidate(group)
        # finish_requests removes running and waiting rows. Dropping only
        # running left a requeued parent in waiting with FINISHED_ERROR, and
        # the next schedule() died on that status.
        self.scheduler.finish_requests(group.request_id, RequestStatus.FINISHED_ERROR)

    def requeue_group(self, req_id: str) -> list[str]:
        """Put the whole group back on the waiting queue, from its prompt.

        Preempting one beam and recomputing it would desynchronize the others.
        The parent is preempted. Siblings are dropped. No client output is
        emitted; the search starts again when the parent is admitted.
        """
        group_id = self.req_to_group.get(req_id)
        if group_id is None or group_id not in self.groups:
            return []
        group = self.groups[group_id]
        scheduler = self.scheduler
        removed = list(group.slots)
        parent = scheduler.requests.get(group.request_id)
        if parent is None:
            survivor = next(
                (
                    scheduler.requests[slot]
                    for slot in removed
                    if slot in scheduler.requests
                ),
                None,
            )
            if survivor is None:
                self._forget_group(group_id)
                return removed
            # The original id was dropped when that beam lost. Rebuild it
            # from a survivor so the prompt and encoder inputs stay.
            parent = Request(
                request_id=group.request_id,
                prompt_token_ids=list(survivor.prompt_token_ids or []),
                sampling_params=survivor.sampling_params,
                pooling_params=None,
                client_index=group.client_index,
                arrival_time=survivor.arrival_time,
                mm_features=survivor.mm_features,
                lora_request=survivor.lora_request,
                priority=survivor.priority,
            )
            parent.status = RequestStatus.RUNNING
            scheduler.requests[group.request_id] = parent
        for slot in removed:
            if slot == group.request_id:
                continue
            self._drop_slot(slot, RequestStatus.FINISHED_ABORTED)
        parent.replace_output_tokens([])
        parent.block_hashes.clear()
        self._preempt_running_request(parent)
        self._invalidate(group)
        group.slots = [group.request_id]
        group.generated = [[]]
        group.cum_logprobs = [0.0]
        group.finished.clear()
        group.pending.clear()
        group.next_child = 0
        self.req_to_group[group.request_id] = group.request_id
        self.install_ids.discard(group.request_id)
        gone = set(removed)
        self.pending_reassigns = [
            item for item in self.pending_reassigns if item.req_id not in gone
        ]
        return removed

    def _preempt_running_request(self, request: Request) -> None:
        scheduler = self.scheduler
        scheduler.running = [
            req for req in scheduler.running if req.request_id != request.request_id
        ]
        preempt = getattr(scheduler, "_preempt_request", None)
        if preempt is not None:
            if request.status != RequestStatus.RUNNING:
                request.status = RequestStatus.RUNNING
            preempt(request, time.time())
            return
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.num_output_placeholders = 0
        waiting = getattr(scheduler, "waiting", None)
        if waiting is not None:
            waiting.prepend_request(request)

    def _next_kv_victim(self, group: BeamGroup) -> Request | None:
        """Non-beam requests first, then the newest other beam row."""
        scheduler = self.scheduler
        can_free = getattr(scheduler, "_request_blocks_can_be_freed", None)
        group_ids = set(group.slots)

        def usable(request: Request) -> bool:
            if request.request_id in group_ids:
                return False
            return can_free is None or can_free(request)

        running = [req for req in scheduler.running if usable(req)]
        non_beam = [req for req in running if not self.owns(req.request_id)]
        if non_beam:
            return non_beam[-1]
        beam_rows = [req for req in running if self.owns(req.request_id)]
        if beam_rows:
            return beam_rows[-1]
        return None

    def _preempt_until_forks_fit(
        self, group: BeamGroup, planned: list[tuple[str, int]]
    ) -> bool:
        """Free blocks the way a failed ``allocate_slots`` does.

        Returns false when the group itself cannot fit, even alone.
        """
        tried: set[str] = set()
        while not self._forks_fit(planned):
            victim = self._next_kv_victim(group)
            if victim is None or victim.request_id in tried:
                return False
            tried.add(victim.request_id)
            if self.owns(victim.request_id):
                self.requeue_group(victim.request_id)
            else:
                self._preempt_running_request(victim)
        return True

    def abort_group(self, req_id: str) -> list[str]:
        """Free the whole group. The client output is flushed on the next update."""
        group_id = self.req_to_group.get(req_id)
        if group_id is None or group_id not in self.groups:
            return []
        group = self.groups[group_id]
        self.pending_outputs.append(
            EngineCoreOutput(
                request_id=group.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ABORT,
            )
        )
        ids = list(group.slots)
        self._release_slots(group, RequestStatus.FINISHED_ABORTED, emit=False)
        return ids

    def take_reassigns(self, scheduled_ids: set[str]) -> list[BeamReassign]:
        ready: list[BeamReassign] = []
        keep: list[BeamReassign] = []
        for item in self.pending_reassigns:
            if item.req_id in scheduled_ids:
                ready.append(item)
            else:
                keep.append(item)
        self.pending_reassigns = keep
        return ready

    def _step(
        self, group: BeamGroup, outputs: dict[int, list[EngineCoreOutput]]
    ) -> None:
        gpu = self._gpu_results.pop(group.request_id, None)
        if gpu is not None and gpu.generation != group.generation:
            # The group was requeued or finished while this step was in flight.
            # Leave pending alone: those samples belong to the reset group.
            return
        per_beam = [
            group.pending[slot] for slot in group.slots if slot in group.pending
        ]
        group.pending.clear()
        if gpu is not None:
            result = gpu.to_step(group.generated)
            if result is None:
                return
        elif any(not pairs for pairs in per_beam) or len(per_beam) != len(group.slots):
            logger.error(
                "Beam group %s sampled without logprobs; stopping it.",
                group.request_id,
            )
            self._error_into(
                group,
                outputs,
                f"Beam group {group.request_id} sampled without logprobs.",
            )
            return
        else:
            result = select_beams(
                per_beam,
                group.generated,
                group.cum_logprobs,
                beam_width=group.width,
                eos_token_ids=group.eos_token_ids,
                generated_before=len(group.generated[0]) if group.generated else 0,
                max_tokens=group.max_tokens,
                patience=group.patience,
                existing_finished=len(group.finished),
                ignore_eos=group.ignore_eos,
            )
        group.finished.extend(result.finished)
        if result.stop or not result.live:
            self._emit_and_release(group, outputs)
            return
        self._install_live(group, result.live, outputs)

    def _install_live(
        self,
        group: BeamGroup,
        live: list[Any],
        outputs: dict[int, list[EngineCoreOutput]],
    ) -> None:
        scheduler = self.scheduler
        policy = self.fork_policy
        if policy == "error":
            self.fork_policy_events.append("error")
            self._error_into(
                group,
                outputs,
                (f"Not enough free KV blocks to fork beam group {group.request_id}."),
            )
            return
        if policy == "shrink" and len(live) > 1:
            self.fork_policy_events.append("shrink")
            live = list(live[:1])
        old_slots = list(group.slots)
        free = max(0, scheduler.max_num_running_reqs - len(scheduler.running))
        # Existing slots are reused. Only a beam past that needs a new row.
        if len(live) > len(old_slots) + free:
            live = list(live[: len(old_slots) + free])
        if not live:
            self._error_into(
                group,
                outputs,
                (
                    f"No free sequence slot for beam group {group.request_id} "
                    f"(beam_width={group.width}, "
                    f"--max-num-seqs={scheduler.max_num_running_reqs})."
                ),
            )
            return
        kv_len = {
            slot: scheduler.requests[slot].num_computed_tokens for slot in old_slots
        }
        sources = {old_slots[choice.parent_index] for choice in live}
        dest_for_index: list[str | None] = []
        for index, _choice in enumerate(live):
            dest_for_index.append(old_slots[index] if index < len(old_slots) else None)

        # A slot that is both overwritten and still read as a source keeps its
        # blocks under a hold id. Moving the list is not a copy, so the worker
        # never sees a chained block copy.
        overwritten = {
            dest
            for dest, choice in ((dest_for_index[i], live[i]) for i in range(len(live)))
            if dest is not None and dest != old_slots[choice.parent_index]
        }
        preserved_ids = {slot for slot in overwritten if slot in sources}
        planned: list[tuple[str, int]] = []
        for index, choice in enumerate(live):
            source_slot = old_slots[choice.parent_index]
            dest_id = dest_for_index[index]
            if not (dest_id == source_slot and source_slot not in preserved_ids):
                planned.append((source_slot, kv_len[source_slot]))
        if not self._forks_fit(planned) and not self._preempt_until_forks_fit(
            group, planned
        ):
            self._error_into(
                group,
                outputs,
                f"Not enough free KV blocks to fork beam group {group.request_id}.",
            )
            return

        preserved: dict[str, str] = {}
        new_slots: list[str] = []
        new_generated: list[list[int]] = []
        new_cum: list[float] = []
        created_ids: list[str] = []
        try:
            for slot in preserved_ids:
                hold = f"{slot}#hold"
                scheduler.kv_cache_manager.move_request_blocks(slot, hold)
                preserved[slot] = hold

            parent = scheduler.requests[group.request_id]
            for index, choice in enumerate(live):
                source_slot = old_slots[choice.parent_index]
                source_id = preserved.get(source_slot, source_slot)
                dest_id = dest_for_index[index]
                created = dest_id is None
                if created and not self._has_room(group):
                    # The beams already installed stay. Never finish empty.
                    break
                if created:
                    dest = self._new_child(parent, group)
                    dest_id = dest.request_id
                    created_ids.append(dest_id)
                    scheduler.requests[dest_id] = dest
                    scheduler.running.append(dest)
                    self.install_ids.add(dest_id)
                    self.req_to_group[dest_id] = group.request_id
                else:
                    dest = scheduler.requests[dest_id]
                assert dest_id is not None
                if not (dest_id == source_slot and source_slot not in preserved):
                    scheduler.kv_cache_manager.fork_beam(
                        source_id, dest_id, kv_len[source_slot]
                    )
                dest.replace_output_tokens(list(choice.tokens))
                if not created:
                    self.pending_reassigns.append(
                        BeamReassign(
                            req_id=dest_id,
                            token_ids=list(dest._all_token_ids),
                            num_computed_tokens=dest.num_computed_tokens,
                            block_ids=scheduler.kv_cache_manager.get_block_ids(dest_id),
                        )
                    )
                new_slots.append(dest_id)
                new_generated.append(list(choice.tokens))
                new_cum.append(choice.cum_logprob)

            self.pending_holds.extend(preserved.values())
            if not new_slots:
                self._error_into(
                    group,
                    outputs,
                    (
                        f"No free sequence slot for beam group {group.request_id} "
                        f"(beam_width={group.width}, "
                        f"--max-num-seqs={scheduler.max_num_running_reqs})."
                    ),
                )
                return
            kept = set(new_slots)
            for slot in old_slots:
                if slot not in kept:
                    self._drop_slot(slot, RequestStatus.FINISHED_ABORTED)
            group.slots = new_slots
            group.generated = new_generated
            group.cum_logprobs = new_cum
        except ValueError:
            logger.exception(
                "Beam group %s ran out of KV blocks while forking; stopping it.",
                group.request_id,
            )
            for extra in created_ids:
                self._drop_slot(extra, RequestStatus.FINISHED_ABORTED)
            for hold in preserved.values():
                scheduler.kv_cache_manager.free_request_id(hold)
            if group.request_id in self.groups:
                self._error_into(
                    group,
                    outputs,
                    f"Not enough free KV blocks to fork beam group {group.request_id}.",
                )

    def _emit_and_release(
        self, group: BeamGroup, outputs: dict[int, list[EngineCoreOutput]]
    ) -> None:
        ranked = rank_hypotheses(group.finished, group.length_penalty)
        best = ranked[: group.num_return]
        tokens: list[int] = []
        reason = FinishReason.LENGTH
        # EOS is already removed from the token list. The detokenizer drops the
        # last id on STOP, which would then be a content token.
        stop_token_omitted = False
        cum_logprob: float | None = None
        if best:
            hyp = best[0]
            tokens = list(hyp.tokens)
            cum_logprob = float(hyp.cum_logprob)
            if tokens and tokens[-1] in group.eos_token_ids and not group.include_stop:
                tokens = tokens[:-1]
                stop_token_omitted = True
            reason = (
                FinishReason.STOP
                if hyp.finish_reason == "stop"
                else FinishReason.LENGTH
            )
            if reason != FinishReason.STOP:
                stop_token_omitted = False
        status = (
            RequestStatus.FINISHED_STOPPED
            if reason == FinishReason.STOP
            else RequestStatus.FINISHED_LENGTH_CAPPED
        )
        outputs[group.client_index].append(
            EngineCoreOutput(
                request_id=group.request_id,
                new_token_ids=tokens,
                finish_reason=reason,
                stop_token_omitted=stop_token_omitted,
                beam_cumulative_logprob=cum_logprob,
            )
        )
        self._release_slots(group, status, emit=False)

    def _release_slots(
        self, group: BeamGroup, status: RequestStatus, emit: bool
    ) -> None:
        scheduler = self.scheduler
        ids = list(group.slots)
        id_set = set(ids)
        scheduler.running = [
            req for req in scheduler.running if req.request_id not in id_set
        ]
        for slot in ids:
            request = scheduler.requests.get(slot)
            if request is None or request.is_finished():
                self.req_to_group.pop(slot, None)
                continue
            request.status = status
            scheduler._free_request(request)
            self.req_to_group.pop(slot, None)
        self.groups.pop(group.request_id, None)
        self.install_ids.difference_update(ids)
        self.pending_reassigns = [
            item for item in self.pending_reassigns if item.req_id not in id_set
        ]
        if emit:
            return

    def _drop_slot(self, req_id: str, status: RequestStatus) -> None:
        scheduler = self.scheduler
        request = scheduler.requests.get(req_id)
        scheduler.running = [
            req for req in scheduler.running if req.request_id != req_id
        ]
        self.req_to_group.pop(req_id, None)
        self.install_ids.discard(req_id)
        if request is None or request.is_finished():
            return
        request.status = status
        scheduler._free_request(request)

    def _free_pending_holds(self) -> None:
        kv = self.scheduler.kv_cache_manager
        for hold in self.pending_holds:
            kv.free_request_id(hold)
        self.pending_holds.clear()

    def _has_room(self, group: BeamGroup) -> bool:
        running = len(self.scheduler.running)
        return running < self.scheduler.max_num_running_reqs

    def _forks_fit(self, forks: list[tuple[str, int]]) -> bool:
        if not forks:
            return True
        if self.fork_policy == "preempt" and self._fork_policy_forced < 2:
            # The caller checks once, then the preemption loop checks again.
            # Refuse both so a victim is preempted, then allow the fork.
            self._fork_policy_forced += 1
            if self._fork_policy_forced == 1:
                self.fork_policy_events.append("preempt")
            return False
        can = getattr(self.scheduler.kv_cache_manager, "can_fork_beams", None)
        if can is None:
            return True
        return can(forks)

    def _new_child(self, parent: Request, group: BeamGroup) -> Request:
        group.next_child += 1
        child = Request(
            request_id=f"{group.request_id}#b{group.next_child}",
            prompt_token_ids=list(parent.prompt_token_ids or []),
            sampling_params=parent.sampling_params,
            pooling_params=None,
            client_index=parent.client_index,
            arrival_time=parent.arrival_time,
            mm_features=parent.mm_features,
            lora_request=parent.lora_request,
            priority=parent.priority,
        )
        child.status = RequestStatus.RUNNING
        return child

    def _client_index(self, req_id: str) -> int:
        group = self.groups.get(req_id)
        if group is not None:
            return group.client_index
        request = self.scheduler.requests.get(req_id)
        return 0 if request is None else request.client_index

    @staticmethod
    def _force_score_params(params: Any, num_logprobs: int) -> None:
        # Scores are the post-processor distribution. Temperature and top-k
        # would either rescale it or drop the tail the beam step still ranks.
        if (
            params.temperature != 0
            or params.top_k not in (0, -1)
            or params.top_p < 1
            or params.min_p not in (0, 0.0)
        ):
            logger.warning_once(
                "Engine beam search scores the full processed distribution: "
                "temperature, top_k, top_p and min_p on this request are ignored."
            )
        params.temperature = 0.0
        params.top_k = 0
        params.top_p = 1.0
        params.min_p = 0.0
        current = params.logprobs or 0
        if current < num_logprobs:
            params.logprobs = num_logprobs


def _fork_policy_from_env() -> str | None:
    """``VLLM_BEAM_FORK_POLICY`` is shrink, preempt, or error. Unset is off.

    Read once when the controller is created. The schedule loop does not
    look at it. ``_install_live`` checks the stored value, which stays None
    unless a test set the variable or the attribute.
    """
    value = os.environ.get("VLLM_BEAM_FORK_POLICY", "").strip().lower()
    if value in {"shrink", "preempt", "error"}:
        return value
    return None


def _logprob_pairs(row: LogprobsLists | None) -> list[tuple[int, float]]:
    if row is None or len(row.logprob_token_ids) == 0:
        return []
    token_ids = row.logprob_token_ids
    logprobs = row.logprobs
    if token_ids.ndim == 2:
        token_ids = token_ids[0]
        logprobs = logprobs[0]
    return [(int(token), float(logprob)) for token, logprob in zip(token_ids, logprobs)]
