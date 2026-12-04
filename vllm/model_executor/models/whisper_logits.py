# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 logits processor for Whisper timestamp tokens.

Enable it with ``--logits-processors
vllm.model_executor.models.whisper_logits.WhisperTimestampLogitsProcessor``
and pass the token ids in ``SamplingParams.extra_args``:

* ``whisper_timestamp_begin``: id of ``<|0.00|>`` (defaults to
  ``whisper_no_timestamps_token_id + 1``).
* ``whisper_no_timestamps_token_id``: id of ``<|notimestamps|>``.
* ``whisper_eos_token_id``: EOS id.
* ``whisper_max_initial_timestamp_index``: optional cap on the first timestamp.

Requests without those keys are left unchanged, so the processor can be
registered on an engine that also serves other models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.model_executor.models.whisper_timestamp import (
    apply_whisper_timestamp_logits,
)
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsProcessor,
)

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )


_BEGIN = "whisper_timestamp_begin"
_NO_TIMESTAMPS = "whisper_no_timestamps_token_id"
_EOS = "whisper_eos_token_id"
_MAX_INITIAL = "whisper_max_initial_timestamp_index"


class WhisperTimestampLogitsProcessor(LogitsProcessor):
    """Per-row Whisper timestamp mask. See ``whisper_timestamp``."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        req_states: LogitsProcRequestState,
    ) -> None:
        self.req_states = req_states
        self._cfg: list[dict[str, Any] | None] = [None] * req_states.max_num_reqs

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = sampling_params.extra_args
        if not extra or _NO_TIMESTAMPS not in extra:
            return
        for key in (_NO_TIMESTAMPS, _EOS):
            _require_int(extra, key)
        if _BEGIN in extra:
            _require_int(extra, _BEGIN)
        if _MAX_INITIAL in extra and extra[_MAX_INITIAL] is not None:
            _require_int(extra, _MAX_INITIAL)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        extra = sampling_params.extra_args or {}
        if _NO_TIMESTAMPS not in extra or _EOS not in extra:
            self._cfg[req_idx] = None
            return False
        no_timestamps = int(extra[_NO_TIMESTAMPS])
        self._cfg[req_idx] = {
            "timestamp_begin": int(extra.get(_BEGIN, no_timestamps + 1)),
            "no_timestamps_token_id": no_timestamps,
            "eos_token_id": int(extra[_EOS]),
            "max_initial_timestamp_index": (
                None
                if extra.get(_MAX_INITIAL) is None
                else int(extra[_MAX_INITIAL])
            ),
        }
        return True

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        import torch

        active = False
        for slot in ctx.idx_mapping_np:
            if self._cfg[int(slot)] is not None:
                active = True
                break
        if not active:
            return logits

        prompt_len_np = self.req_states.prompt_len.np
        token_rows = self.req_states.all_token_ids.gpu
        for row, slot in enumerate(ctx.idx_mapping_np):
            cfg = self._cfg[int(slot)]
            if cfg is None:
                continue
            prompt_len = int(prompt_len_np[int(slot)])
            total_len = int(ctx.seq_lens_upper_bound_np[row])
            generated = token_rows[int(slot), prompt_len:total_len].tolist()
            row_logits = logits[row].tolist()
            masked = apply_whisper_timestamp_logits(generated, row_logits, **cfg)
            logits[row] = torch.tensor(masked, dtype=logits.dtype, device=logits.device)
        return logits


def _require_int(extra: dict[str, Any], key: str) -> None:
    value = extra.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an int, got {value!r}")
