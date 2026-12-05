# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Each beam fork fallback, driven on a GPU through the engine.

The hook is a test attribute on the live controller. It is unset in a
normal process, so the serving path does not consult it beyond one
attribute check on a fork.
"""

import pytest
import torch

from vllm import SamplingParams
from vllm.assets.audio import AudioAsset

MODEL = "openai/whisper-tiny"
PROMPT = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
MAX_TOKENS = 16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fork-policy paths need a GPU"
)


def _audio():
    return AudioAsset("mary_had_lamb").audio_and_sample_rate


def _scheduler(llm):
    client = llm.llm_engine.engine_core
    core = getattr(client, "engine_core", None)
    assert core is not None, "fork-policy test needs an in-process engine"
    return core.scheduler


def _free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def _beam_params() -> SamplingParams:
    return SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        beam_width=2,
        length_penalty=1.0,
        beam_patience=1.0,
    )


def _greedy_params() -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)


def _prompt():
    return {
        "prompt": PROMPT,
        "multi_modal_data": {"audio": _audio()},
    }


def _assert_clean(scheduler, baseline_free: int) -> None:
    controller = scheduler.beam_controller
    assert controller.groups == {}
    assert controller.req_to_group == {}
    assert controller.pending_holds == []
    assert scheduler.requests == {}
    assert _free_blocks(scheduler) == baseline_free


def test_fork_policies_run_on_the_gpu(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False, raising=False)
    prompt = _prompt()
    with vllm_runner(
        MODEL,
        dtype="half",
        max_model_len=448,
        max_num_seqs=8,
        max_logprobs=20,
        limit_mm_per_prompt={"audio": 1},
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.4,
        async_scheduling=True,
        beam_search_impl="engine",
        logprobs_mode="processed_logprobs",
    ) as runner:
        llm = runner.get_llm()
        scheduler = _scheduler(llm)
        controller = scheduler.beam_controller
        assert controller.fork_policy is None
        baseline = _free_blocks(scheduler)

        solo = llm.generate([prompt], _greedy_params())
        solo_tokens = list(solo[0].outputs[0].token_ids)
        assert solo_tokens
        assert solo[0].outputs[0].finish_reason in ("stop", "length")
        _assert_clean(scheduler, baseline)

        # Keep the best beam when a fork is refused.
        controller.fork_policy = "shrink"
        controller.fork_policy_events.clear()
        shrunk = llm.generate([prompt], _beam_params())
        shrunk_out = shrunk[0].outputs[0]
        assert "shrink" in controller.fork_policy_events
        assert shrunk_out.finish_reason in ("stop", "length")
        assert shrunk_out.text.strip()
        assert list(shrunk_out.token_ids)
        assert shrunk_out.finish_reason != "abort"
        _assert_clean(scheduler, baseline)

        # A greedy neighbor is preempted, then the fork is allowed.
        controller.fork_policy = "preempt"
        controller.fork_policy_events.clear()
        controller._fork_policy_forced = 0
        mixed = llm.generate(
            [prompt, prompt],
            [_beam_params(), _greedy_params()],
        )
        assert "preempt" in controller.fork_policy_events
        assert len(mixed) == 2
        beam_out, greedy_out = mixed[0].outputs[0], mixed[1].outputs[0]
        assert beam_out.finish_reason in ("stop", "length")
        assert greedy_out.finish_reason in ("stop", "length")
        assert beam_out.text.strip()
        assert greedy_out.text.strip()
        assert list(beam_out.token_ids)
        assert list(greedy_out.token_ids)
        _assert_clean(scheduler, baseline)

        # The beam request fails. The greedy request in the same batch does not.
        controller.fork_policy = "error"
        controller.fork_policy_events.clear()
        failed = llm.generate(
            [prompt, prompt],
            [_beam_params(), _greedy_params()],
        )
        assert "error" in controller.fork_policy_events
        errors = [item for item in failed if item.outputs[0].finish_reason == "error"]
        goods = [
            item
            for item in failed
            if item.outputs[0].finish_reason in ("stop", "length")
        ]
        assert len(errors) == 1
        assert len(goods) == 1
        assert errors[0].outputs[0].finish_reason == "error"
        assert goods[0].outputs[0].text.strip()
        assert list(goods[0].outputs[0].token_ids)
        _assert_clean(scheduler, baseline)


PROCESSOR = "vllm.model_executor.models.whisper_logits:WhisperTimestampLogitsProcessor"


def _runner_kwargs(**extra):
    kwargs = dict(
        dtype="half",
        max_model_len=448,
        max_num_seqs=8,
        max_logprobs=20,
        limit_mm_per_prompt={"audio": 1},
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.4,
        async_scheduling=True,
        beam_search_impl="engine",
        logprobs_mode="processed_logprobs",
    )
    kwargs.update(extra)
    return kwargs


def _in_process(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False, raising=False)


def test_beam_timestamp_error_finishes_the_client_request(vllm_runner, monkeypatch):
    """A timestamp failure on a beam row is the client's error, not empty text."""
    _in_process(monkeypatch)
    from vllm.model_executor.models.whisper_logits import (
        WhisperTimestampLogitsProcessor,
    )

    prompt = _prompt()
    WhisperTimestampLogitsProcessor.fail_beam_requests = False
    try:
        with vllm_runner(
            MODEL,
            logits_processors=[PROCESSOR],
            **_runner_kwargs(),
        ) as runner:
            llm = runner.get_llm()
            scheduler = _scheduler(llm)
            baseline = _free_blocks(scheduler)
            WhisperTimestampLogitsProcessor.fail_beam_requests = True
            failed = llm.generate(
                [prompt, prompt],
                [_beam_params(), _greedy_params()],
            )
            beam_out = failed[0].outputs[0]
            greedy_out = failed[1].outputs[0]
            assert beam_out.finish_reason == "error"
            assert beam_out.finish_reason != "length"
            assert greedy_out.finish_reason in ("stop", "length")
            assert greedy_out.text.strip()
            assert list(greedy_out.token_ids)
            _assert_clean(scheduler, baseline)
    finally:
        WhisperTimestampLogitsProcessor.fail_beam_requests = False


def test_low_memory_async_gpu_select_stays_up(vllm_runner, monkeypatch):
    """KV pressure with async scheduling and device selection does not crash."""
    _in_process(monkeypatch)
    monkeypatch.setenv("VLLM_BEAM_GPU_SELECT", "1")
    prompt = _prompt()
    with vllm_runner(
        MODEL,
        num_gpu_blocks_override=48,
        **_runner_kwargs(),
    ) as runner:
        llm = runner.get_llm()
        scheduler = _scheduler(llm)
        baseline = _free_blocks(scheduler)
        outputs = llm.generate(
            [prompt, prompt, prompt, prompt],
            [_beam_params(), _greedy_params(), _beam_params(), _greedy_params()],
        )
        assert len(outputs) == 4
        for item in outputs:
            out = item.outputs[0]
            assert out.finish_reason in ("stop", "length", "error")
            if out.finish_reason != "error":
                assert out.text.strip()
                assert list(out.token_ids)
        _assert_clean(scheduler, baseline)
