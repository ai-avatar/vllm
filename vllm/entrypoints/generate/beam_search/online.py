# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import math
from abc import ABC
from collections.abc import AsyncGenerator, Mapping

import numpy as np

from vllm import CompletionOutput, RequestOutput
from vllm.engine.protocol import EngineClient
from vllm.inputs import EngineInput
from vllm.lora.request import LoRARequest
from vllm.renderers import BaseRenderer
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.utils import random_uuid
from vllm.utils.async_utils import collect_from_async_generator
from vllm.v1.core.sched.beam import select_beams

from .utils import (
    BeamSearchSequence,
    create_sort_beams_key_function,
    get_beam_search_eos_token_ids,
)


class BeamSearchOnlineMixin(ABC):
    """online serving for beam search."""

    renderer: BaseRenderer
    engine_client: EngineClient

    async def _generate_beam_step(
        self,
        beams: list[BeamSearchSequence],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        trace_headers: Mapping[str, str] | None,
        session_id: str | None,
        priority: int,
        data_parallel_rank: int | None,
    ) -> list[RequestOutput]:
        """Run one token for every beam. One engine step when the client can batch."""
        request_id_batch = f"{request_id}-{random_uuid()}"
        prompts = [beam.get_prompt() for beam in beams]
        ids = [f"{request_id_batch}-beam-{i}" for i in range(len(beams))]
        add_requests = getattr(self.engine_client, "add_requests", None)
        lora = beams[0].lora_request
        same_lora = all(beam.lora_request == lora for beam in beams)
        if add_requests is not None and len(beams) > 1 and same_lora:
            queues = await add_requests(
                list(zip(ids, prompts, [sampling_params] * len(beams))),
                lora_request=lora,
                trace_headers=trace_headers,
                priority=priority,
                data_parallel_rank=data_parallel_rank,
                session_id=session_id,
            )

            async def drain(queue) -> RequestOutput:
                finished = False
                out: RequestOutput | None = None
                while not finished:
                    out = queue.get_nowait() or await queue.get()
                    finished = out.finished
                assert out is not None
                return out

            return list(await asyncio.gather(*(drain(queue) for queue in queues)))

        tasks = [
            asyncio.create_task(
                collect_from_async_generator(
                    self.engine_client.generate(
                        prompt,
                        sampling_params,
                        req_id,
                        lora_request=beam.lora_request,
                        trace_headers=trace_headers,
                        session_id=session_id,
                        priority=priority,
                        data_parallel_rank=data_parallel_rank,
                    )
                )
            )
            for beam, prompt, req_id in zip(beams, prompts, ids)
        ]
        return [item[0] for item in await asyncio.gather(*tasks)]

    def _advance_ct2_beams(
        self,
        all_beams: list[BeamSearchSequence],
        output: list[RequestOutput],
        prompt: EngineInput,
        tokenized_length: int,
        beam_width: int,
        eos_token_ids: set[int],
        step: int,
        max_tokens: int,
        params: BeamSearchParams,
        completed: list[BeamSearchSequence],
        allowed: set[int] | None,
        ignore_eos: bool,
        include_stop_str_in_output: bool,
    ) -> tuple[list[BeamSearchSequence], bool]:
        per_beam: list[list[tuple[int, float]]] = []
        for result in output:
            row = {}
            if result.outputs[0].logprobs is not None:
                row = result.outputs[0].logprobs[0]
            if allowed is not None:
                row = {token: score for token, score in row.items() if token in allowed}
            per_beam.append(
                [(int(token), float(score.logprob)) for token, score in row.items()]
            )
        prompt_ids = all_beams[0].tokens[:tokenized_length]
        selected = select_beams(
            per_beam,
            [beam.tokens[tokenized_length:] for beam in all_beams],
            [beam.cum_logprob for beam in all_beams],
            beam_width=beam_width,
            eos_token_ids=set(eos_token_ids),
            generated_before=step,
            max_tokens=max_tokens,
            patience=params.patience,
            existing_finished=len(completed),
            ignore_eos=ignore_eos,
        )
        eos = set(eos_token_ids)
        for hyp in selected.finished:
            tokens = list(hyp.tokens)
            if tokens and tokens[-1] in eos and not include_stop_str_in_output:
                tokens = tokens[:-1]
            completed.append(
                BeamSearchSequence(
                    orig_prompt=prompt,
                    tokens=prompt_ids + tokens,
                    # One entry per generated token, including EOS, so the
                    # length penalty matches the historical frontend score.
                    logprobs=[{}] * len(hyp.tokens),
                    cum_logprob=hyp.cum_logprob,
                    finish_reason=hyp.finish_reason,
                    stop_reason=hyp.tokens[-1] if hyp.finish_reason == "stop" else None,
                )
            )
        new_beams = []
        for choice in selected.live:
            parent = all_beams[choice.parent_index]
            new_beams.append(
                BeamSearchSequence(
                    orig_prompt=prompt,
                    tokens=prompt_ids + list(choice.tokens),
                    logprobs=parent.logprobs + [{}],
                    lora_request=parent.lora_request,
                    cum_logprob=choice.cum_logprob,
                )
            )
        return new_beams, selected.stop

    async def beam_search(
        self,
        prompt: EngineInput,
        request_id: str,
        params: BeamSearchParams,
        lora_request: LoRARequest | None = None,
        trace_headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        beam_width = params.beam_width
        max_tokens = params.max_tokens
        ignore_eos = params.ignore_eos
        temperature = params.temperature
        length_penalty = params.length_penalty
        include_stop_str_in_output = params.include_stop_str_in_output
        self.engine_client.input_processor.resolve_watermarking(params)

        tokenizer = self.renderer.get_tokenizer()

        if prompt["type"] == "embeds":
            raise NotImplementedError("Embedding prompt not supported for beam search")

        # Extract prompt tokens and text based on model type
        decoder_prompt = (
            prompt if prompt["type"] != "enc_dec" else prompt["decoder_prompt"]
        )
        prompt_text = decoder_prompt.get("prompt")
        prompt_token_ids = decoder_prompt["prompt_token_ids"]

        tokenized_length = len(prompt_token_ids)

        logprobs_num = 2 * beam_width
        sampling_params = SamplingParams(
            logprobs=logprobs_num,
            max_tokens=1,
            temperature=temperature,
            watermarking=False,
            detokenize=False,
        )
        params.configure_logprobs(
            sampling_params, self.engine_client.input_processor.vllm_config
        )
        allowed = set(params.allowed_token_ids) if params.allowed_token_ids else None
        eos_token_ids = get_beam_search_eos_token_ids(
            self.engine_client.input_processor.generation_config_fields,
            tokenizer.eos_token_id,
        )
        sort_beams_key = create_sort_beams_key_function(length_penalty)
        all_beams = [
            BeamSearchSequence(
                orig_prompt=prompt,
                tokens=prompt_token_ids,
                cum_logprob=0,
                logprobs=[],
                lora_request=lora_request,
            )
        ]
        completed = []

        for step in range(max_tokens):
            output = await self._generate_beam_step(
                all_beams,
                sampling_params,
                request_id,
                trace_headers=trace_headers,
                session_id=session_id,
                priority=priority,
                data_parallel_rank=data_parallel_rank,
            )

            for result in output:
                # check for error finish reason and abort beam search
                if result.outputs[0].finish_reason == "error":
                    # yield error output and terminate beam search
                    yield RequestOutput(
                        request_id=request_id,
                        prompt=prompt_text,
                        outputs=[
                            CompletionOutput(
                                index=0,
                                text="",
                                token_ids=[],
                                cumulative_logprob=None,
                                logprobs=None,
                                finish_reason="error",
                            )
                        ],
                        finished=True,
                        prompt_token_ids=prompt_token_ids,
                        prompt_logprobs=None,
                    )
                    return

            if any(result.outputs[0].finish_reason == "abort" for result in output):
                for beam in all_beams:
                    beam.finish_reason = "abort"
                break

            if math.isfinite(params.patience):
                all_beams, done = self._advance_ct2_beams(
                    all_beams,
                    output,
                    prompt,
                    tokenized_length,
                    beam_width,
                    eos_token_ids,
                    step,
                    max_tokens,
                    params,
                    completed,
                    allowed,
                    ignore_eos,
                    include_stop_str_in_output,
                )
                if done or not all_beams:
                    break
                continue

            candidates = []
            for i, result in enumerate(output):
                current_beam = all_beams[i]

                if result.outputs[0].logprobs is not None:
                    logprobs = result.outputs[0].logprobs[0]
                    if allowed is not None:
                        logprobs = {
                            token: score
                            for token, score in sorted(
                                logprobs.items(),
                                key=lambda item: item[1].logprob,
                                reverse=True,
                            )
                            if token in allowed and math.isfinite(score.logprob)
                        }
                        for score in logprobs.values():
                            score.rank = None
                    for token_id, logprob_obj in logprobs.items():
                        candidate_logprob = (
                            current_beam.cum_logprob + logprob_obj.logprob
                        )
                        if token_id in eos_token_ids and not ignore_eos:
                            completed.append(
                                BeamSearchSequence(
                                    orig_prompt=prompt,
                                    tokens=current_beam.tokens + [token_id]
                                    if include_stop_str_in_output
                                    else current_beam.tokens,
                                    logprobs=current_beam.logprobs + [logprobs],
                                    cum_logprob=candidate_logprob,
                                    finish_reason="stop",
                                    stop_reason=token_id,
                                )
                            )
                        else:
                            candidates.append(
                                (
                                    candidate_logprob,
                                    int(token_id),
                                    current_beam,
                                    logprobs,
                                )
                            )

            # Processing non-EOS tokens
            candidate_logprobs = np.fromiter(
                (candidate[0] for candidate in candidates),
                dtype=np.float64,
                count=len(candidates),
            )
            if len(candidates) <= beam_width:
                topn_idx = np.argsort(-candidate_logprobs)
            else:
                topn_idx = np.argpartition(
                    -candidate_logprobs,
                    beam_width - 1,
                )[:beam_width]
                topn_idx = topn_idx[np.argsort(-candidate_logprobs[topn_idx])]

            new_beams = []
            for idx in topn_idx:
                cum_logprob, token_id, current_beam, logprobs = candidates[int(idx)]
                new_beams.append(
                    BeamSearchSequence(
                        orig_prompt=prompt,
                        tokens=current_beam.tokens + [token_id],
                        logprobs=current_beam.logprobs + [logprobs],
                        lora_request=current_beam.lora_request,
                        cum_logprob=cum_logprob,
                    )
                )

            # Finished hypotheses never change score. Keep only the ones that
            # could still be returned, preserving insertion order on ties.
            if len(completed) > beam_width:
                completed = sorted(completed, key=sort_beams_key, reverse=True)[
                    :beam_width
                ]
            all_beams = new_beams
            if not all_beams:
                break

        completed.extend(all_beams)
        sorted_completed = sorted(completed, key=sort_beams_key, reverse=True)
        best_beams = sorted_completed[:beam_width]

        for beam in best_beams:
            if beam.tokens[-1] in eos_token_ids and not ignore_eos:
                # Skip the eos token in the text.
                tokens = beam.tokens[tokenized_length:-1]
            else:
                tokens = beam.tokens[tokenized_length:]
            beam.text = tokenizer.decode(
                tokens, skip_special_tokens=params.skip_special_tokens
            )

        yield RequestOutput(
            request_id=request_id,
            prompt=prompt_text,
            outputs=[
                CompletionOutput(
                    text=beam.text,  # type: ignore
                    cumulative_logprob=beam.cum_logprob,
                    token_ids=beam.tokens[tokenized_length:],
                    index=i,
                    logprobs=beam.logprobs,
                    finish_reason=beam.finish_reason
                    if beam.finish_reason is not None
                    else "length",
                    stop_reason=beam.stop_reason,
                )
                for (i, beam) in enumerate(best_beams)
            ],
            finished=True,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=None,
        )
