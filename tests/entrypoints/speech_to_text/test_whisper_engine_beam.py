# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine beam search matches the frontend reference on whisper-tiny.

Skipped when CUDA is not available. Greedy sampling with the flag left off
is compared with greedy sampling while the flag is on and ``beam_width`` is
unset, which must not change the tokens.
"""

import pytest
import torch

from vllm import SamplingParams
from vllm.assets.audio import AudioAsset
from vllm.sampling_params import BeamSearchParams

MODEL = "openai/whisper-tiny"
PROMPT = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
MAX_TOKENS = 32


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="whisper beam search needs a GPU"
)


def _audio():
    return AudioAsset("mary_had_lamb").audio_and_sample_rate


def test_engine_beam_matches_frontend_and_greedy_is_unchanged(vllm_runner):
    audio = _audio()
    prompt = {"prompt": PROMPT, "multi_modal_data": {"audio": audio}}
    greedy = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    common = dict(
        dtype="half",
        max_model_len=448,
        max_num_seqs=8,
        max_logprobs=20,
        limit_mm_per_prompt={"audio": 1},
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.4,
        async_scheduling=False,
        logprobs_mode="processed_logprobs",
    )

    with vllm_runner(MODEL, beam_search_impl="frontend", **common) as frontend:
        llm = frontend.get_llm()
        frontend_greedy = llm.generate([prompt], greedy)
        frontend_beam = llm.beam_search(
            [prompt],
            BeamSearchParams(
                beam_width=2,
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                patience=1.0,
                length_penalty=1.0,
            ),
        )
    greedy_tokens = list(frontend_greedy[0].outputs[0].token_ids)
    prompt_len = len(frontend_greedy[0].prompt_token_ids)
    frontend_tokens = frontend_beam[0].sequences[0].tokens[prompt_len:]

    with vllm_runner(MODEL, beam_search_impl="engine", **common) as engine:
        llm = engine.get_llm()
        engine_greedy = llm.generate([prompt], greedy)
        engine_beam = llm.generate(
            [prompt],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                beam_width=2,
                length_penalty=1.0,
                beam_patience=1.0,
            ),
        )
    assert list(engine_greedy[0].outputs[0].token_ids) == greedy_tokens
    engine_tokens = list(engine_beam[0].outputs[0].token_ids)
    if engine_tokens != frontend_tokens:
        limit = min(len(engine_tokens), len(frontend_tokens))
        mismatch = next(
            (i for i in range(limit) if engine_tokens[i] != frontend_tokens[i]),
            limit,
        )
        raise AssertionError(
            "engine beam tokens diverged from the frontend reference at "
            f"index {mismatch}: engine={engine_tokens} "
            f"frontend={frontend_tokens}. A mismatch on the first forked "
            "beam means last_sampled_tokens still holds the slot's argmax "
            "from _apply_beam_reassigns."
        )
