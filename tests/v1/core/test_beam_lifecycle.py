# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regressions for engine beam search after the A100 runs.

KV exhaustion stops the group with an error, or preempts someone else.
Client abort drops the group. A beam wider than --max-num-seqs is rejected.
Sibling slots stay reserved. The finished hypothesis keeps its last word.
"""

from collections import defaultdict

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import beam_row_skips_async_placeholder
from vllm.v1.core.sched.beam import BeamChoice, Hypothesis
from vllm.v1.core.sched.beam_controller import BeamSearchController
from vllm.v1.engine import FinishReason
from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer
from vllm.v1.engine.output_processor import detokenizer_stop_terminated
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.model_runner import assign_last_sampled_tokens

pytestmark = pytest.mark.cpu_test


class _KV:
    def __init__(self) -> None:
        self.forks: list[tuple[str, str, int]] = []
        self.freed: list[str] = []
        self.allow = True
        self.boom = False

    def can_fork_beams(self, forks: list[tuple[str, int]]) -> bool:
        return self.allow

    def fork_beam(self, src: str, dst: str, num_tokens: int) -> None:
        if self.boom:
            raise ValueError("Cannot get 1 free blocks from the pool")
        self.forks.append((src, dst, num_tokens))

    def move_request_blocks(self, src: str, dst: str) -> None:
        return None

    def get_block_ids(self, req_id: str) -> list[list[int]]:
        return [[1]]

    def free_request_id(self, req_id: str) -> None:
        self.freed.append(req_id)


class _Sched:
    def __init__(self, max_seqs: int = 8) -> None:
        self.requests: dict[str, Request] = {}
        self.running: list[Request] = []
        self.max_num_running_reqs = max_seqs
        self.num_spec_tokens = 0
        self.kv_cache_manager = _KV()
        self.vllm_config = type(
            "C", (), {"model_config": type("M", (), {"max_logprobs": 20})()}
        )()
        self.freed: list[str] = []
        self.beam_controller: BeamSearchController | None = None

    def _free_request(self, request: Request, delay_free_blocks: bool = False) -> None:
        self.freed.append(request.request_id)
        self.requests.pop(request.request_id, None)

    def finish_requests(
        self,
        request_ids: str | list[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """The subset of Scheduler.finish_requests these tests reach."""
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = [request_ids]
        elif request_ids is not None:
            request_ids = list(request_ids)
        else:
            request_ids = list(self.requests)
        controller = self.beam_controller
        if controller is not None:
            request_ids = controller.expand_ids(request_ids)
        finished: list[Request] = []
        waiting_to_remove: list[Request] = []
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            finished.append(request)
            if request.status == RequestStatus.RUNNING:
                self.running = [req for req in self.running if req is not request]
            else:
                waiting_to_remove.append(request)
            request.status = finished_status
            self._free_request(request)
        if waiting_to_remove:
            self.waiting.remove_requests(waiting_to_remove)
        if controller is not None:
            controller.drop_finished(list(request_ids))
        return finished


def _request(req_id: str, width: int = 2) -> Request:
    params = SamplingParams(
        temperature=0,
        max_tokens=8,
        beam_width=width,
        beam_patience=1.0,
        length_penalty=1.0,
    )
    request = Request(
        request_id=req_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=params,
        pooling_params=None,
    )
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = 3
    return request


def _controller(max_seqs: int = 8) -> tuple[BeamSearchController, _Sched, Request]:
    sched = _Sched(max_seqs)
    parent = _request("parent", width=2)
    sched.requests["parent"] = parent
    sched.running.append(parent)
    controller = BeamSearchController(sched)
    sched.beam_controller = controller
    controller.register(parent)
    return controller, sched, parent


def test_reassign_replaces_the_slots_stale_argmax():
    # whisper-tiny step 3 beam 1 was 2283 (the slot's argmax) instead of 337.
    last = torch.zeros(4, 1, dtype=torch.long)
    last[1, 0] = 2283
    assign_last_sampled_tokens(last, [1], [337])
    assert int(last[1, 0]) == 337
    assert int(last[0, 0]) == 0


def test_kv_shortage_is_an_error_when_the_group_cannot_fit_alone():
    controller, sched, _parent = _controller()
    sched.kv_cache_manager.allow = False
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert sched.kv_cache_manager.forks == []
    assert "parent" not in controller.groups
    assert controller.req_to_group == {}
    output = outputs[0][0]
    assert output.finish_reason == FinishReason.ERROR
    assert output.error is not None
    assert "KV" in output.error.message
    assert output.finish_reason != FinishReason.ABORT


def test_kv_raise_during_fork_is_caught():
    controller, sched, _parent = _controller()
    sched.kv_cache_manager.allow = True
    sched.kv_cache_manager.boom = True
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert "parent" not in controller.groups
    assert controller.req_to_group == {}
    output = outputs[0][0]
    assert output.finish_reason == FinishReason.ERROR
    assert output.error is not None
    assert "KV" in output.error.message


def test_drop_finished_clears_groups_without_freeing_twice():
    controller, sched, parent = _controller()
    controller.req_to_group["parent#b1"] = "parent"
    controller.groups["parent"].slots.append("parent#b1")
    controller.pending_holds.append("parent#hold")
    controller.drop_finished(["parent", "parent#b1"])
    assert controller.groups == {}
    assert controller.req_to_group == {}
    assert controller.pending_holds == []
    assert sched.kv_cache_manager.freed == ["parent#hold"]
    assert sched.freed == []
    assert parent.request_id == "parent"
    controller.drop_finished(["parent"])


def test_beam_wider_than_max_seqs_is_rejected():
    controller, _sched, parent = _controller(max_seqs=2)
    # Rebuild at width 4 against a limit of 2.
    wide = _request("wide", width=4)
    controller.register(wide)
    assert controller.admission("wide", num_running=0) == "reject"
    controller.reject_unfittable(wide)
    assert "wide" not in controller.groups
    error = controller.pending_outputs[-1]
    assert error.finish_reason == FinishReason.ERROR
    assert error.error is not None
    assert "beam_width=4" in error.error.message
    assert "--max-num-seqs=2" in error.error.message
    assert controller.admission(parent.request_id, num_running=0) == "admit"
    assert controller.admission(parent.request_id, num_running=1) == "wait"


def test_finished_beam_keeps_the_last_content_token():
    controller, _sched, _parent = _controller()
    group = controller.groups["parent"]
    group.eos_token_ids = {2}
    group.include_stop = False
    group.finished = [
        Hypothesis(tokens=[10, 11, 2], cum_logprob=-0.2, finish_reason="stop")
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._emit_and_release(group, outputs)
    output = outputs[0][0]
    assert output.new_token_ids == [10, 11]
    assert output.finish_reason == FinishReason.STOP
    assert output.stop_token_omitted is True
    assert detokenizer_stop_terminated(output.finish_reason, True) is False
    assert detokenizer_stop_terminated(FinishReason.STOP, False) is True
    assert detokenizer_stop_terminated(FinishReason.LENGTH, False) is False


class _Det(BaseIncrementalDetokenizer):
    def __init__(self) -> None:
        super().__init__(type("R", (), {"sampling_params": _Params()})())

    def decode_next(self, next_token_id: int) -> str:
        return chr(ord("a") + next_token_id)


class _Params:
    stop = None
    min_tokens = 0
    include_stop_str_in_output = False


def test_detokenizer_keeps_the_last_token_when_stop_was_already_removed():
    kept = _Det()
    kept.update([0, 1, 2], stop_terminated=False)
    assert kept.output_text == "abc"
    assert kept.token_ids == [0, 1, 2]
    dropped = _Det()
    dropped.update([0, 1, 2], stop_terminated=True)
    assert dropped.output_text == "ab"
    assert dropped.token_ids == [0, 1, 2]


def test_beam_rows_skip_async_placeholders():
    controller, _sched, _parent = _controller()

    class _Owns:
        def owns(self, req_id: str) -> bool:
            return controller.owns(req_id)

    assert beam_row_skips_async_placeholder(_Owns(), "parent") is True
    assert beam_row_skips_async_placeholder(_Owns(), "other") is False
    assert beam_row_skips_async_placeholder(None, "parent") is False


class _Wait:
    def __init__(self) -> None:
        self.items: list[Request] = []

    def prepend_request(self, request: Request) -> None:
        self.items.insert(0, request)

    def remove_requests(self, requests: list[Request]) -> None:
        ids = {req.request_id for req in requests}
        self.items = [req for req in self.items if req.request_id not in ids]


def test_outstanding_child_slots_block_over_admission():
    # max_num_seqs=16, eight beam-2 parents, then more beam-2 requests.
    sched = _Sched(max_seqs=16)
    controller = BeamSearchController(sched)
    for i in range(8):
        req = _request(f"p{i}", width=2)
        sched.requests[req.request_id] = req
        controller.register(req)
        occupied = len(sched.running) + controller.outstanding_child_slots()
        assert controller.admission(req.request_id, occupied) == "admit"
        sched.running.append(req)
    assert controller.outstanding_child_slots() == 8
    extra = _request("extra", width=2)
    sched.requests["extra"] = extra
    controller.register(extra)
    occupied = len(sched.running) + controller.outstanding_child_slots()
    assert occupied == 16
    assert controller.admission("extra", occupied) == "wait"

    # The reserved slots were given away. Installing must not abort empty.
    for i in range(8):
        greedy = _request(f"g{i}", width=1)
        greedy.sampling_params = SamplingParams(max_tokens=4)
        sched.requests[greedy.request_id] = greedy
        sched.running.append(greedy)
    assert len(sched.running) == 16
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["p0"], live, outputs)
    finished = [item for batch in outputs.values() for item in batch]
    assert finished == []
    assert controller.groups["p0"].slots == ["p0"]
    assert controller.groups["p0"].generated == [[7]]
    assert all(item.finish_reason != FinishReason.ABORT for item in finished)
    assert all(item.new_token_ids for item in finished)


def test_kv_pressure_preempts_a_non_beam_request_then_forks():
    controller, sched, _parent = _controller()
    greedy = _request("greedy", width=1)
    greedy.sampling_params = SamplingParams(max_tokens=4)
    sched.requests["greedy"] = greedy
    sched.running.append(greedy)
    sched.waiting = _Wait()
    state = {"free": 0}

    def can_fork(_forks: list[tuple[str, int]]) -> bool:
        return state["free"] >= 1

    def preempt(request: Request, _timestamp: float) -> None:
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        state["free"] += 1
        sched.waiting.prepend_request(request)

    sched.kv_cache_manager.can_fork_beams = can_fork
    sched._preempt_request = preempt
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert [item.finish_reason for batch in outputs.values() for item in batch] == []
    assert greedy.status == RequestStatus.PREEMPTED
    assert "parent" in controller.groups
    assert len(controller.groups["parent"].slots) == 2
    assert controller.groups["parent"].generated == [[7], [8]]
    assert sched.kv_cache_manager.forks


def test_requeue_group_restarts_from_the_prompt():
    controller, sched, parent = _controller()
    sched.waiting = _Wait()
    child = _request("parent#b1", width=2)
    sched.requests[child.request_id] = child
    sched.running.append(child)
    parent.replace_output_tokens([9, 8])
    group = controller.groups["parent"]
    group.slots = ["parent", child.request_id]
    group.generated = [[9], [8]]
    group.cum_logprobs = [-0.1, -0.2]
    controller.req_to_group[child.request_id] = "parent"
    removed = controller.requeue_group("parent")
    assert set(removed) == {"parent", "parent#b1"}
    assert parent.status == RequestStatus.PREEMPTED
    assert parent.num_output_tokens == 0
    assert parent.num_computed_tokens == 0
    assert group.slots == ["parent"]
    assert group.generated == [[]]
    assert group.cum_logprobs == [0.0]
    assert child.request_id not in sched.requests
    assert all(req.request_id != "parent" for req in sched.running)
    assert sched.waiting.items[0].request_id == "parent"


def test_fork_policy_shrink_keeps_the_best_beam():
    controller, _sched, _parent = _controller()
    controller.fork_policy = "shrink"
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert outputs == defaultdict(list) or not any(outputs.values())
    assert controller.fork_policy_events == ["shrink"]
    assert controller.groups["parent"].generated == [[7]]
    assert controller.groups["parent"].slots == ["parent"]
    assert controller.req_to_group == {"parent": "parent"}


def test_fork_policy_error_is_not_an_empty_abort():
    controller, sched, _parent = _controller()
    controller.fork_policy = "error"
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    output = outputs[0][0]
    assert output.finish_reason == FinishReason.ERROR
    assert output.error is not None
    assert output.finish_reason != FinishReason.ABORT
    assert "parent" not in controller.groups
    assert controller.req_to_group == {}
    assert controller.fork_policy_events == ["error"]
    parent = sched.requests.get("parent")
    assert parent is None or parent.is_finished()


def test_fork_policy_preempt_frees_a_non_beam_request_then_forks():
    controller, sched, _parent = _controller()
    controller.fork_policy = "preempt"
    greedy = _request("greedy", width=1)
    greedy.sampling_params = SamplingParams(max_tokens=4)
    sched.requests["greedy"] = greedy
    sched.running.append(greedy)
    sched.waiting = _Wait()
    sched._preempt_request = lambda request, _ts: (
        setattr(request, "status", RequestStatus.PREEMPTED),
        setattr(request, "num_computed_tokens", 0),
        sched.waiting.prepend_request(request),
    )
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert not any(outputs.values())
    assert controller.fork_policy_events == ["preempt"]
    assert greedy.status == RequestStatus.PREEMPTED
    assert len(controller.groups["parent"].slots) == 2
    assert controller.groups["parent"].generated == [[7], [8]]


def test_gpu_beam_result_steps_without_host_logprobs():
    from vllm.v1.core.sched.beam_select import DeviceBeamChoice, DeviceBeamStep

    controller, _sched, _parent = _controller()
    controller.set_gpu_results(
        {
            "parent": DeviceBeamStep(
                live=[
                    DeviceBeamChoice(0, 7, -0.1),
                    DeviceBeamChoice(0, 8, -0.2),
                ],
                finished=[],
                stop=False,
            )
        }
    )
    outputs: dict[int, list] = defaultdict(list)
    controller.advance(outputs)
    assert not any(outputs.values())
    assert controller.groups["parent"].generated == [[7], [8]]
    assert controller._gpu_results == {}


def test_gpu_select_flag_off_skips_the_plan(monkeypatch):
    monkeypatch.setenv("VLLM_BEAM_GPU_SELECT", "0")
    controller, _sched, _parent = _controller()
    assert controller.plan_select({"parent": 1}) is None
    monkeypatch.setenv("VLLM_BEAM_GPU_SELECT", "1")
    planned = controller.plan_select({"parent": 1})
    assert planned is not None
    assert planned.groups[0].request_id == "parent"
    assert planned.groups[0].generation == 0


def test_fork_policy_unset_records_nothing():
    controller, _sched, _parent = _controller()
    assert controller.fork_policy is None
    live = [
        BeamChoice(tokens=[7], cum_logprob=-0.1, parent_index=0),
        BeamChoice(tokens=[8], cum_logprob=-0.2, parent_index=0),
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._install_live(controller.groups["parent"], live, outputs)
    assert controller.fork_policy_events == []
    assert len(controller.groups["parent"].slots) == 2


def test_inflight_beam_step_holds_one_phase():
    controller, _sched, _parent = _controller()
    assert controller.beam_step_in_flight() is False
    controller.note_beam_step(11)
    assert controller.defer_beam_row("parent") is True
    assert controller.defer_beam_row("greedy") is False
    assert controller.hold_new_beam("parent") is True
    assert controller.hold_new_beam("greedy") is False
    controller.note_beam_step(12)
    controller.complete_beam_step(11)
    assert controller.beam_step_in_flight() is True
    controller.complete_beam_step(12)
    assert controller.beam_step_in_flight() is False
    assert controller.defer_beam_row("parent") is False


def test_stale_gpu_result_is_dropped_after_requeue():
    from vllm.v1.core.sched.beam_select import DeviceBeamChoice, DeviceBeamStep

    controller, sched, parent = _controller()
    sched.waiting = _Wait()
    group = controller.groups["parent"]
    controller.set_gpu_results(
        {
            "parent": DeviceBeamStep(
                live=[DeviceBeamChoice(0, 7, -0.1)],
                finished=[],
                stop=False,
                generation=group.generation,
            )
        }
    )
    controller.requeue_group("parent")
    assert group.generation == 1
    assert "parent" not in controller._gpu_results
    # The result was planned against the old group: parent index 1, one slot.
    stale = DeviceBeamStep(
        live=[DeviceBeamChoice(1, 9, 0.0)],
        finished=[],
        stop=False,
        generation=0,
    )
    controller.set_gpu_results({"parent": stale})
    assert "parent" not in controller._gpu_results
    controller._gpu_results["parent"] = stale
    outputs: dict[int, list] = defaultdict(list)
    controller.advance(outputs)
    assert group.generated == [[]]
    assert not any(outputs.values())
    assert parent.status == RequestStatus.PREEMPTED
    bad = DeviceBeamStep(
        live=[DeviceBeamChoice(1, 9, 0.0)],
        finished=[],
        stop=False,
        generation=group.generation,
    )
    controller.set_gpu_results({"parent": bad})
    controller.advance(outputs)
    assert group.generated == [[]]
    assert not any(outputs.values())


def test_error_finishes_a_requeued_parent():
    controller, sched, parent = _controller()
    sched.waiting = _Wait()
    controller.requeue_group("parent")
    assert parent.status == RequestStatus.PREEMPTED
    assert sched.waiting.items[0].request_id == "parent"
    outputs: dict[int, list] = defaultdict(list)
    controller._error_into(
        controller.groups["parent"],
        outputs,
        "Not enough free KV blocks to fork beam group parent.",
    )
    assert parent.status == RequestStatus.FINISHED_ERROR
    assert sched.waiting.items == []
    assert "parent" not in controller.groups
    assert controller.req_to_group == {}
    assert all(req.request_id != "parent" for req in sched.running)
    batch = [item for items in outputs.values() for item in items]
    assert len(batch) == 1
    assert batch[0].request_id == "parent"
    assert batch[0].finish_reason == FinishReason.ERROR
    assert batch[0].error is not None
    assert "KV" in batch[0].error.message


def test_timestamp_error_on_a_beam_slot_fails_the_parent():
    controller, sched, parent = _controller()
    child = _request("parent#b1", width=2)
    sched.requests[child.request_id] = child
    sched.running.append(child)
    group = controller.groups["parent"]
    group.slots = ["parent", child.request_id]
    controller.req_to_group[child.request_id] = "parent"
    grouped, plain = controller.split_processor_errors(
        {
            "parent#b1": "Whisper timestamp processor failed: boom",
            "other": "plain failure",
        }
    )
    assert grouped == {"parent": "Whisper timestamp processor failed: boom"}
    assert plain == {"other": "plain failure"}
    outputs: dict[int, list] = defaultdict(list)
    controller.fail_groups(grouped, outputs)
    assert parent.status == RequestStatus.FINISHED_ERROR
    assert child.request_id not in sched.requests
    assert "parent" not in controller.groups
    assert controller.req_to_group == {}
    batch = [item for items in outputs.values() for item in items]
    assert [item.request_id for item in batch] == ["parent"]
    assert batch[0].finish_reason == FinishReason.ERROR
    assert batch[0].error is not None
    assert "boom" in batch[0].error.message


def test_gpu_select_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_BEAM_GPU_SELECT", raising=False)
    from vllm.v1.core.sched.beam_select import beam_gpu_select_enabled

    assert beam_gpu_select_enabled() is False
    controller, _sched, _parent = _controller()
    assert controller.plan_select({"parent": 1}) is None
    monkeypatch.setenv("VLLM_BEAM_GPU_SELECT", "1")
    assert beam_gpu_select_enabled() is True


def test_finished_beam_emits_cumulative_logprob_to_logprobs_processor():
    import numpy as np

    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.v1.outputs import LogprobsLists

    controller, _sched, _parent = _controller()
    group = controller.groups["parent"]
    group.eos_token_ids = {2}
    group.include_stop = False
    group.finished = [
        Hypothesis(tokens=[10, 11, 2], cum_logprob=-3.75, finish_reason="stop")
    ]
    outputs: dict[int, list] = defaultdict(list)
    controller._emit_and_release(group, outputs)
    output = outputs[0][0]
    assert output.beam_cumulative_logprob == pytest.approx(-3.75)

    # Even when packed_logprobs is present from another request in the same step
    # (with an empty slice for this beam row), cumulative_logprob must carry the
    # winning hypothesis score instead of staying 0.0.
    empty_packed = LogprobsLists(
        logprob_token_ids=np.empty((0, 0), dtype=np.int32),
        logprobs=np.empty((0, 0), dtype=np.float32),
        sampled_token_ranks=np.empty((0,), dtype=np.int32),
        cu_num_generated_tokens=[0, 0],
    )
    req_with_lp = EngineCoreRequest(
        request_id="parent",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8, logprobs=4, beam_width=2),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    proc_with_lp = LogprobsProcessor.from_new_request(None, req_with_lp)
    proc_with_lp.update_from_output(output, empty_packed, 0)
    assert proc_with_lp.cumulative_logprob == pytest.approx(-3.75)

    # Also populates cumulative_logprob when per-token logprobs were not requested.
    req_no_lp = EngineCoreRequest(
        request_id="parent",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8, beam_width=2),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    proc_no_lp = LogprobsProcessor.from_new_request(None, req_no_lp)
    proc_no_lp.update_from_output(output, None, 0)
    assert proc_no_lp.cumulative_logprob == pytest.approx(-3.75)
