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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.core.sched.beam import (
    Hypothesis,
    rank_hypotheses,
    select_beams,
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
            missing = any(slot not in group.pending for slot in group.slots)
            if not group.slots or missing:
                continue
            try:
                self._step(group, outputs)
            except Exception:
                # A fork that runs out of blocks used to raise out of
                # update_from_output and kill every in-flight request.
                logger.exception(
                    "Beam group %s failed; aborting it so the engine stays up.",
                    group.request_id,
                )
                if group.request_id in self.groups:
                    try:
                        self._abort_into(group, outputs)
                    except Exception:
                        logger.exception(
                            "Failed to abort beam group %s.", group.request_id
                        )
                        self._forget_group(group.request_id)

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

    def admission(self, req_id: str, num_running: int) -> str:
        """Whether a waiting beam parent may take a running slot.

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

    def _abort_into(
        self, group: BeamGroup, outputs: dict[int, list[EngineCoreOutput]]
    ) -> None:
        outputs[group.client_index].append(
            EngineCoreOutput(
                request_id=group.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ABORT,
            )
        )
        self._release_slots(group, RequestStatus.FINISHED_ABORTED, emit=False)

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
        per_beam = [group.pending[slot] for slot in group.slots]
        group.pending.clear()
        if any(not pairs for pairs in per_beam):
            logger.error(
                "Beam group %s sampled without logprobs; aborting.", group.request_id
            )
            self.abort_group(group.request_id)
            return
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
        old_slots = list(group.slots)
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
        if not self._forks_fit(planned):
            logger.warning(
                "Not enough free KV blocks to fork beam group %s; aborting the group.",
                group.request_id,
            )
            self._abort_into(group, outputs)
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
                if created:
                    if not self._has_room(group):
                        for extra in created_ids:
                            self._drop_slot(extra, RequestStatus.FINISHED_ABORTED)
                        self.pending_holds.extend(preserved.values())
                        self._abort_into(group, outputs)
                        return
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
            kept = set(new_slots)
            for slot in old_slots:
                if slot not in kept:
                    self._drop_slot(slot, RequestStatus.FINISHED_ABORTED)
            group.slots = new_slots
            group.generated = new_generated
            group.cum_logprobs = new_cum
        except ValueError:
            logger.exception(
                "Beam group %s ran out of KV blocks while forking; aborting it.",
                group.request_id,
            )
            for extra in created_ids:
                self._drop_slot(extra, RequestStatus.FINISHED_ABORTED)
            for hold in preserved.values():
                scheduler.kv_cache_manager.free_request_id(hold)
            if group.request_id in self.groups:
                self._abort_into(group, outputs)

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
        if best:
            hyp = best[0]
            tokens = list(hyp.tokens)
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


def _logprob_pairs(row: LogprobsLists | None) -> list[tuple[int, float]]:
    if row is None or len(row.logprob_token_ids) == 0:
        return []
    token_ids = row.logprob_token_ids
    logprobs = row.logprobs
    if token_ids.ndim == 2:
        token_ids = token_ids[0]
        logprobs = logprobs[0]
    return [(int(token), float(logprob)) for token, logprob in zip(token_ids, logprobs)]
