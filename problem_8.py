import torch
import triton
import triton.language as tl
import math
from typing import Optional

class FlashAttention2Function(torch.autograd.Function):
    """
    Triton implementation of FlashAttention-2, supports causal attention and GQA.
    """
    @staticmethod
    def forward(ctx, q, k, v, is_causal=True, softmax_scale: Optional[float] = None):
        batch, n_heads, seq_len, head_dim = q.shape
        n_kv_heads = k.shape[1]

        assert is_causal, "This kernel only supports causal attention"
        assert n_heads % n_kv_heads == 0, "num_attention_heads must be divisible by num_kv_heads"

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(head_dim)

        o = torch.empty_like(q)
        M = torch.empty((batch, n_heads, seq_len), device=q.device, dtype=torch.float32)

        BLOCK_M, BLOCK_N = 128, 64
        grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)
        
        # TODO: Add your forward kernel here
        forward_kernel[grid](
            q, k, v, o, M,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            M.stride(0), M.stride(1), M.stride(2),
            batch, n_heads, n_kv_heads, seq_len, head_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=head_dim,
            SCALE=softmax_scale,
            IS_CAUSAL=is_causal,
            num_warps=4,
            num_stages=3,
        )

        ctx.save_for_backward(q, k, v, o, M)
        ctx.softmax_scale = softmax_scale
        ctx.num_heads = n_heads
        ctx.num_kv_heads = n_kv_heads
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        batch, n_heads, seq_len, head_dim = q.shape
        n_kv_heads = ctx.num_kv_heads

        dq = torch.empty_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        # [OPTIONAL BONUS] STUDENT IMPLEMENTATION REQUIRED
        # Implement the Triton backward kernel for GQA from scratch.
        # You should:
        #   1. Precompute delta = sum(dO * O)
        #   2. Recompute attention probabilities P = softmax(QK^T)
        #   3. Use delta + dO to accumulate gradients for dq, dk, dv
        #   4. Respect GQA mapping and causal mask
        delta = torch.sum(o * do, dim=-1, dtype=torch.float32)

        dq = torch.empty_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)

        BLOCK_M = 128
        BLOCK_N = 64

        grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)

        backward_kernel[grid](
            q, k, v, do, M, delta, dq, dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            M.stride(0), M.stride(1), M.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            batch, n_heads, n_kv_heads, seq_len, head_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=head_dim,
            SCALE=ctx.softmax_scale,
            IS_CAUSAL=ctx.is_causal,
            num_warps=4,
            num_stages=3,
        )
        
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None


@triton.jit
def forward_kernel(
    Q_PTR, K_PTR, V_PTR, O_PTR, M_PTR,
    STRIDE_QB, STRIDE_QH, STRIDE_QM, STRIDE_QD,
    STRIDE_KB, STRIDE_KH, STRIDE_KM, STRIDE_KD,
    STRIDE_VB, STRIDE_VH, STRIDE_VM, STRIDE_VD,
    STRIDE_OB, STRIDE_OH, STRIDE_OM, STRIDE_OD,
    STRIDE_MB, STRIDE_MH, STRIDE_MM,
    BATCH, N_HEADS, N_KV_HEADS, SEQ_LEN, HEAD_DIM,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // N_HEADS
    head = pid_bh % N_HEADS
    group_size = N_HEADS // N_KV_HEADS
    kv_head = head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    q_ptr = Q_PTR + batch * STRIDE_QB + head * STRIDE_QH + offs_m[:, None] * STRIDE_QM + offs_d[None, :] * STRIDE_QD
    q_mask = offs_m[:, None] < SEQ_LEN
    q = tl.load(q_ptr, mask=q_mask, other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n_cur = start_n + offs_n
        n_mask = offs_n_cur < SEQ_LEN

        k_ptr = K_PTR + batch * STRIDE_KB + kv_head * STRIDE_KH + offs_n_cur[:, None] * STRIDE_KM + offs_d[None, :] * STRIDE_KD
        k = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        s += tl.dot(q, k.trans())
        s *= SCALE

        if IS_CAUSAL:
            causal_mask = offs_m[:, None] >= offs_n_cur[None, :]
            s = tl.where(causal_mask, s, -float("inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        p = tl.exp(s - m_new[:, None])

        alpha = tl.exp(m_i - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptr = V_PTR + batch * STRIDE_VB + kv_head * STRIDE_VH + offs_n_cur[:, None] * STRIDE_VM + offs_d[None, :] * STRIDE_VD
        v = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)

        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new

    m_i = m_i + tl.log(l_i)

    o_ptr = O_PTR + batch * STRIDE_OB + head * STRIDE_OH + offs_m[:, None] * STRIDE_OM + offs_d[None, :] * STRIDE_OD
    tl.store(o_ptr, (acc / l_i[:, None]).to(O_PTR.dtype.element_ty), mask=q_mask)

    m_ptr = M_PTR + batch * STRIDE_MB + head * STRIDE_MH + offs_m * STRIDE_MM
    tl.store(m_ptr, m_i, mask=offs_m < SEQ_LEN)


@triton.jit
def backward_kernel(
    Q_PTR, K_PTR, V_PTR, DO_PTR, M_PTR, DELTA_PTR, DQ_PTR, DK_PTR, DV_PTR,
    STRIDE_QB, STRIDE_QH, STRIDE_QM, STRIDE_QD,
    STRIDE_KB, STRIDE_KH, STRIDE_KM, STRIDE_KD,
    STRIDE_VB, STRIDE_VH, STRIDE_VM, STRIDE_VD,
    STRIDE_DOB, STRIDE_DOH, STRIDE_DOM, STRIDE_DOD,
    STRIDE_MB, STRIDE_MH, STRIDE_MM,
    STRIDE_DELTAB, STRIDE_DELTAH, STRIDE_DELTAM,
    STRIDE_DQB, STRIDE_DQH, STRIDE_DQM, STRIDE_DQD,
    STRIDE_DKB, STRIDE_DKH, STRIDE_DKM, STRIDE_DKD,
    STRIDE_DVB, STRIDE_DVH, STRIDE_DVM, STRIDE_DVD,
    BATCH, N_HEADS, N_KV_HEADS, SEQ_LEN, HEAD_DIM,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // N_HEADS
    head = pid_bh % N_HEADS
    group_size = N_HEADS // N_KV_HEADS
    kv_head = head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    q_mask = offs_m < SEQ_LEN

    q_ptr = Q_PTR + batch * STRIDE_QB + head * STRIDE_QH + offs_m[:, None] * STRIDE_QM + offs_d[None, :] * STRIDE_QD
    q = tl.load(q_ptr, mask=q_mask[:, None], other=0.0)

    do_ptr = DO_PTR + batch * STRIDE_DOB + head * STRIDE_DOH + offs_m[:, None] * STRIDE_DOM + offs_d[None, :] * STRIDE_DOD
    do_i = tl.load(do_ptr, mask=q_mask[:, None], other=0.0)

    m_ptr = M_PTR + batch * STRIDE_MB + head * STRIDE_MH + offs_m * STRIDE_MM
    m_i = tl.load(m_ptr, mask=q_mask, other=0.0)

    delta_ptr = DELTA_PTR + batch * STRIDE_DELTAB + head * STRIDE_DELTAH + offs_m * STRIDE_DELTAM
    delta_i = tl.load(delta_ptr, mask=q_mask, other=0.0)

    dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n_cur = start_n + offs_n
        n_mask = offs_n_cur < SEQ_LEN

        k_ptr = K_PTR + batch * STRIDE_KB + kv_head * STRIDE_KH + offs_n_cur[:, None] * STRIDE_KM + offs_d[None, :] * STRIDE_KD
        k_j = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        s_ij = tl.dot(q, k_j.trans()) * SCALE

        if IS_CAUSAL:
            causal_mask = offs_m[:, None] >= offs_n_cur[None, :]
            s_ij = tl.where(causal_mask, s_ij, -float("inf"))

        p_ij = tl.exp(s_ij - m_i[:, None])

        v_ptr = V_PTR + batch * STRIDE_VB + kv_head * STRIDE_VH + offs_n_cur[:, None] * STRIDE_VM + offs_d[None, :] * STRIDE_VD
        v_j = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)

        dp_ij = tl.dot(do_i, v_j.trans())

        ds_ij = p_ij * (dp_ij - delta_i[:, None])

        dq_acc += tl.dot(ds_ij.to(k_j.dtype), k_j) * SCALE

        dk_acc = tl.dot(ds_ij.trans().to(q.dtype), q) * SCALE
        dk_ptr = DK_PTR + batch * STRIDE_DKB + kv_head * STRIDE_DKH + offs_n_cur[:, None] * STRIDE_DKM + offs_d[None, :] * STRIDE_DKD
        tl.atomic_add(dk_ptr, dk_acc, mask=n_mask[:, None])

        dv_acc = tl.dot(p_ij.trans().to(do_i.dtype), do_i)
        dv_ptr = DV_PTR + batch * STRIDE_DVB + kv_head * STRIDE_DVH + offs_n_cur[:, None] * STRIDE_DVM + offs_d[None, :] * STRIDE_DVD
        tl.atomic_add(dv_ptr, dv_acc, mask=n_mask[:, None])

    dq_ptr = DQ_PTR + batch * STRIDE_DQB + head * STRIDE_DQH + offs_m[:, None] * STRIDE_DQM + offs_d[None, :] * STRIDE_DQD
    tl.store(dq_ptr, dq_acc, mask=q_mask[:, None])


def flash_attention_gqa(q, k, v, is_causal=True, softmax_scale=None):
    return FlashAttention2Function.apply(q, k, v, is_causal, softmax_scale)
