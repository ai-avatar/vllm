# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One Triton kernel for a CTranslate2 beam step.

Each program is one beam group. It reads that group's parent rows from the
sampled logprob table and writes the live rows, the finished hypotheses, and
the stop flag. The worker copies those tensors on the async stream. The
scheduler applies them later, and drops a step whose generation no longer
matches the group.

``2 * beam_width`` has to be at most ``MAX_KEEP`` (beam width 32).
"""

from __future__ import annotations

import torch

MAX_KEEP = 64

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "parents",
            "cols",
            "max_width",
            "eos_count",
            "stride_row",
            "stride_col",
            "lp_stride_row",
            "lp_stride_col",
        ]
    )
    def _fused_beam_select_kernel(
        token_ptr,
        logprob_ptr,
        src_ptr,
        cum_ptr,
        width_ptr,
        eos_ptr,
        eos_valid_ptr,
        gen_before_ptr,
        max_tokens_ptr,
        patience_ptr,
        existing_ptr,
        ignore_ptr,
        chosen_joint_ptr,
        chosen_parent_ptr,
        chosen_token_ptr,
        live_parent_ptr,
        live_token_ptr,
        live_cum_ptr,
        live_valid_ptr,
        fin_parent_ptr,
        fin_token_ptr,
        fin_cum_ptr,
        fin_valid_ptr,
        fin_stop_ptr,
        stop_ptr,
        parents,
        cols,
        max_width,
        eos_count,
        stride_row,
        stride_col,
        lp_stride_row,
        lp_stride_col,
        MAX_KEEP: tl.constexpr,
    ):
        group = tl.program_id(0)
        width = tl.load(width_ptr + group)
        gen_before = tl.load(gen_before_ptr + group)
        max_tokens = tl.load(max_tokens_ptr + group)
        patience = tl.load(patience_ptr + group).to(tl.float64)
        existing = tl.load(existing_ptr + group)
        ignore = tl.load(ignore_ptr + group)

        keep = width * 2
        if keep > MAX_KEEP:
            keep = MAX_KEEP
        if keep < 0:
            keep = 0

        # Rank key (-joint, parent, token). A repeated token on one parent
        # keeps the earlier finite column, matching ``select_beams``.
        filled = 0
        running = 1
        while running == 1:
            if filled >= keep:
                running = 0
            else:
                found = 0
                # Typed zeros from a load. ``tl.zeros`` is its own kernel and
                # the interpreter cannot call it once Triton has been imported.
                best_j = tl.load(cum_ptr + group * parents).to(tl.float64) * 0
                best_p = tl.load(src_ptr + group * parents).to(tl.int32) * 0
                best_t = best_p
                p = 0
                while p < parents:
                    use_parent = (gen_before != 0) | (p == 0)
                    if use_parent != 0:
                        row = tl.load(src_ptr + group * parents + p)
                        if row >= 0:
                            cum = tl.load(cum_ptr + group * parents + p).to(tl.float64)
                            c = 0
                            while c < cols:
                                tok = tl.load(
                                    token_ptr + row * stride_row + c * stride_col
                                ).to(tl.int32)
                                lp = tl.load(
                                    logprob_ptr
                                    + row * lp_stride_row
                                    + c * lp_stride_col
                                ).to(tl.float64)
                                finite = (
                                    (lp == lp)
                                    & (lp < float("inf"))
                                    & (lp > -float("inf"))
                                )
                                dup = 0
                                c2 = 0
                                while c2 < c:
                                    tok2 = tl.load(
                                        token_ptr + row * stride_row + c2 * stride_col
                                    ).to(tl.int32)
                                    lp2 = tl.load(
                                        logprob_ptr
                                        + row * lp_stride_row
                                        + c2 * lp_stride_col
                                    ).to(tl.float64)
                                    finite2 = (
                                        (lp2 == lp2)
                                        & (lp2 < float("inf"))
                                        & (lp2 > -float("inf"))
                                    )
                                    if (finite2 != 0) & (tok2 == tok):
                                        dup = 1
                                    c2 += 1
                                if (finite != 0) & (dup == 0):
                                    joint = cum + lp
                                    taken = 0
                                    k = 0
                                    while k < filled:
                                        prev_p = tl.load(
                                            chosen_parent_ptr + group * MAX_KEEP + k
                                        )
                                        prev_t = tl.load(
                                            chosen_token_ptr + group * MAX_KEEP + k
                                        )
                                        if (prev_p == p) & (prev_t == tok):
                                            taken = 1
                                        k += 1
                                    if taken == 0:
                                        take = found == 0
                                        if found != 0:
                                            better_j = joint > best_j
                                            tie_j = joint == best_j
                                            better_p = tie_j & (p < best_p)
                                            better_t = (
                                                tie_j & (p == best_p) & (tok < best_t)
                                            )
                                            take = better_j | better_p | better_t
                                        if take:
                                            found = 1
                                            best_j = joint
                                            best_p = p.to(tl.int32)
                                            best_t = tok.to(tl.int32)
                                c += 1
                    p += 1
                if found == 0:
                    running = 0
                else:
                    base = group * MAX_KEEP + filled
                    tl.store(chosen_joint_ptr + base, best_j)
                    tl.store(chosen_parent_ptr + base, best_p)
                    tl.store(chosen_token_ptr + base, best_t)
                    tl.debug_barrier()
                    filled += 1

        slot = 0
        while slot < max_width:
            out = group * max_width + slot
            tl.store(live_valid_ptr + out, 0)
            tl.store(fin_valid_ptr + out, 0)
            tl.store(fin_stop_ptr + out, 0)
            tl.store(live_parent_ptr + out, 0)
            tl.store(live_token_ptr + out, 0)
            tl.store(live_cum_ptr + out, 0.0)
            tl.store(fin_parent_ptr + out, 0)
            tl.store(fin_token_ptr + out, 0)
            tl.store(fin_cum_ptr + out, 0.0)
            slot += 1

        is_last = (gen_before + 1) >= max_tokens
        secondary = width
        live_n = 0
        fin_n = 0
        k = 0
        limit = width
        if limit > filled:
            limit = filled
        while k < limit:
            base = group * MAX_KEEP + k
            parent = tl.load(chosen_parent_ptr + base)
            token = tl.load(chosen_token_ptr + base)
            joint = tl.load(chosen_joint_ptr + base)
            is_eos = 0
            if ignore == 0:
                e = 0
                while e < eos_count:
                    if tl.load(eos_valid_ptr + group * eos_count + e) != 0:
                        eos_id = tl.load(eos_ptr + group * eos_count + e).to(tl.int32)
                        if eos_id == token:
                            is_eos = 1
                    e += 1
            if (is_eos != 0) | (is_last != 0):
                if fin_n < max_width:
                    out = group * max_width + fin_n
                    tl.store(fin_parent_ptr + out, parent.to(tl.int64))
                    tl.store(fin_token_ptr + out, token.to(tl.int64))
                    tl.store(fin_cum_ptr + out, joint)
                    tl.store(fin_valid_ptr + out, 1)
                    tl.store(fin_stop_ptr + out, is_eos)
                    fin_n += 1
                if is_last == 0:
                    found_repl = 0
                    while (secondary < filled) & (found_repl == 0):
                        sbase = group * MAX_KEEP + secondary
                        stok = tl.load(chosen_token_ptr + sbase)
                        s_eos = 0
                        if ignore == 0:
                            e = 0
                            while e < eos_count:
                                if tl.load(eos_valid_ptr + group * eos_count + e) != 0:
                                    eos_id = tl.load(
                                        eos_ptr + group * eos_count + e
                                    ).to(tl.int32)
                                    if eos_id == stok:
                                        s_eos = 1
                                e += 1
                        if s_eos == 0:
                            if live_n < max_width:
                                out = group * max_width + live_n
                                tl.store(
                                    live_parent_ptr + out,
                                    tl.load(chosen_parent_ptr + sbase).to(tl.int64),
                                )
                                tl.store(live_token_ptr + out, stok.to(tl.int64))
                                tl.store(
                                    live_cum_ptr + out,
                                    tl.load(chosen_joint_ptr + sbase),
                                )
                                tl.store(live_valid_ptr + out, 1)
                                live_n += 1
                            found_repl = 1
                        secondary += 1
            else:
                if live_n < max_width:
                    out = group * max_width + live_n
                    tl.store(live_parent_ptr + out, parent.to(tl.int64))
                    tl.store(live_token_ptr + out, token.to(tl.int64))
                    tl.store(live_cum_ptr + out, joint)
                    tl.store(live_valid_ptr + out, 1)
                    live_n += 1
            k += 1

        # Python ``round`` is half to even. Patience inf never stops early.
        finite = (
            (patience == patience)
            & (patience < float("inf"))
            & (patience > -float("inf"))
        )
        threshold = 1 << 30
        if finite:
            prod = width.to(tl.float64) * patience
            if prod < 0:
                prod = 0.0
            lower = tl.math.floor(prod)
            frac = prod - lower
            lower_i = lower.to(tl.int32)
            half = frac == 0.5
            up = (frac > 0.5) | (half & ((lower_i & 1) != 0))
            threshold = lower_i
            if up:
                threshold = lower_i + 1
        stop = is_last != 0
        if (existing + fin_n) >= threshold:
            stop = 1
        if stop:
            slot = 0
            while slot < max_width:
                tl.store(live_valid_ptr + group * max_width + slot, 0)
                slot += 1
        tl.store(stop_ptr + group, stop)


def launch_fused_beam_select(
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    src: torch.Tensor,
    parent_cum: torch.Tensor,
    width: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_valid: torch.Tensor,
    generated_before: torch.Tensor,
    max_tokens: torch.Tensor,
    patience: torch.Tensor,
    existing: torch.Tensor,
    ignore_eos: torch.Tensor,
    *,
    max_width: int,
):
    """Run the fused step. Tensors are already on the launch device.

    ``token_ids`` and ``logprobs`` are ``[num_reqs, cols]``. ``src`` is
    ``[groups, parents]`` row indices, or -1 when that parent is absent.
    """
    from vllm.v1.core.sched.beam_select import BeamSelectGpu

    if not _HAS_TRITON:
        raise RuntimeError("The fused beam kernel needs Triton.")
    if max_width * 2 > MAX_KEEP:
        raise ValueError(
            f"beam width {max_width} is above the fused kernel limit "
            f"of {MAX_KEEP // 2}."
        )
    group_count, parents = src.shape
    cols = token_ids.shape[-1]
    device = token_ids.device
    eos_count = eos_ids.shape[-1]

    def out_long():
        return torch.empty(group_count, max_width, dtype=torch.long, device=device)

    def out_f64():
        return torch.empty(group_count, max_width, dtype=torch.float64, device=device)

    def out_mask():
        return torch.empty(group_count, max_width, dtype=torch.bool, device=device)

    live_parent = out_long()
    live_token = out_long()
    live_cum = out_f64()
    live_valid = out_mask()
    fin_parent = out_long()
    fin_token = out_long()
    fin_cum = out_f64()
    fin_valid = out_mask()
    fin_is_stop = out_mask()
    stop = torch.empty(group_count, dtype=torch.bool, device=device)
    chosen_joint = torch.empty(
        group_count, MAX_KEEP, dtype=torch.float64, device=device
    )
    chosen_parent = torch.empty(group_count, MAX_KEEP, dtype=torch.int32, device=device)
    chosen_token = torch.empty(group_count, MAX_KEEP, dtype=torch.int32, device=device)

    if group_count > 0 and max_width > 0 and cols > 0 and parents > 0:
        _fused_beam_select_kernel[(group_count,)](
            token_ids,
            logprobs,
            src,
            parent_cum,
            width,
            eos_ids,
            eos_valid,
            generated_before,
            max_tokens,
            patience,
            existing,
            ignore_eos,
            chosen_joint,
            chosen_parent,
            chosen_token,
            live_parent,
            live_token,
            live_cum,
            live_valid.view(torch.int8),
            fin_parent,
            fin_token,
            fin_cum,
            fin_valid.view(torch.int8),
            fin_is_stop.view(torch.int8),
            stop.view(torch.int8),
            parents,
            cols,
            max_width,
            eos_count,
            token_ids.stride(0),
            token_ids.stride(1),
            logprobs.stride(0),
            logprobs.stride(1),
            MAX_KEEP=MAX_KEEP,
            num_warps=1,
        )
    else:
        live_valid.zero_()
        fin_valid.zero_()
        fin_is_stop.zero_()
        stop.zero_()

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
