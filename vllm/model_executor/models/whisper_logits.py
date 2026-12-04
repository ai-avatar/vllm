# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 logits processor for Whisper timestamp tokens.

Enable it with ``--logits-processors
vllm.model_executor.models.whisper_logits:WhisperTimestampLogitsProcessor``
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
    apply_whisper_timestamp_logits_batch,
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
                None if extra.get(_MAX_INITIAL) is None else int(extra[_MAX_INITIAL])
            ),
        }
        return True

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        import torch

        n = len(ctx.idx_mapping_np)
        if n == 0:
            return logits
        active_l: list[bool] = []
        begin_l: list[int] = []
        no_ts_l: list[int] = []
        eos_l: list[int] = []
        cap_l: list[int] = []
        any_active = False
        for slot in ctx.idx_mapping_np:
            cfg = self._cfg[int(slot)]
            if cfg is None:
                active_l.append(False)
                begin_l.append(0)
                no_ts_l.append(0)
                eos_l.append(0)
                cap_l.append(-1)
                continue
            any_active = True
            active_l.append(True)
            begin_l.append(int(cfg["timestamp_begin"]))
            no_ts_l.append(int(cfg["no_timestamps_token_id"]))
            eos_l.append(int(cfg["eos_token_id"]))
            cap = cfg["max_initial_timestamp_index"]
            cap_l.append(-1 if cap is None else int(cap))
        if not any_active:
            return logits

        device = logits.device
        slots = torch.tensor(ctx.idx_mapping_np, dtype=torch.long, device=device)
        prompt_lens = self.req_states.prompt_len.gpu[slots].to(dtype=torch.long)
        seq_lens = torch.tensor(
            ctx.seq_lens_upper_bound_np, dtype=torch.long, device=device
        )
        token_ids = self.req_states.all_token_ids.gpu[slots]
        return apply_whisper_timestamp_logits_batch(
            token_ids,
            logits,
            prompt_lens,
            seq_lens,
            torch.tensor(begin_l, dtype=torch.long, device=device),
            torch.tensor(no_ts_l, dtype=torch.long, device=device),
            torch.tensor(eos_l, dtype=torch.long, device=device),
            torch.tensor(cap_l, dtype=torch.long, device=device),
            torch.tensor(active_l, dtype=torch.bool, device=device),
        )


def _require_int(extra: dict[str, Any], key: str) -> None:
    value = extra.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an int, got {value!r}")
