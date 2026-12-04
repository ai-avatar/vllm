# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regressions for engine beam search after the A100 run.

KV exhaustion aborts the group. Client abort drops the group. A beam wider
than --max-num-seqs is rejected. The finished hypothesis keeps its last word.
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

    def _free_request(self, request: Request, delay_free_blocks: bool = False) -> None:
        self.freed.append(request.request_id)
        self.requests.pop(request.request_id, None)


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
    controller.register(parent)
    return controller, sched, parent


def test_reassign_replaces_the_slots_stale_argmax():
    # whisper-tiny step 3 beam 1 was 2283 (the slot's argmax) instead of 337.
    last = torch.zeros(4, 1, dtype=torch.long)
    last[1, 0] = 2283
    assign_last_sampled_tokens(last, [1], [337])
    assert int(last[1, 0]) == 337
    assert int(last[0, 0]) == 0


def test_kv_shortage_aborts_the_group_and_leaves_the_engine_up():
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
    assert outputs[0][0].finish_reason == FinishReason.ABORT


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
    assert outputs[0][0].finish_reason == FinishReason.ABORT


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
