import torch
import triton
import triton.language as tl
import math
from typing import Optional

@triton.jit
def _flash_attention_forward_swa_kernel(
    # Pointers to Tensors
    Q_ptr, K_ptr, V_ptr, O_ptr, M_ptr,
    # Stride information for tensors
    q_stride_b, q_stride_h, q_stride_s,
    k_stride_b, k_stride_h, k_stride_s,
    v_stride_b, v_stride_h, v_stride_s,
    o_stride_b, o_stride_h, o_stride_s,
    m_stride_b, m_stride_h, m_stride_s,
    # Kernel parameters
    softmax_scale,
    SEQ_LEN,
    N_Q_HEADS,
    N_KV_HEADS,
    WINDOW_SIZE: tl.constexpr,
    SINK_SIZE: tl.constexpr,
    # Constexpr tile sizes
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // N_Q_HEADS
    head_q = pid_bh % N_Q_HEADS
    group_size = N_Q_HEADS // N_KV_HEADS
    head_kv = head_q // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_ptr = Q_ptr + batch * q_stride_b + head_q * q_stride_h + offs_m[:, None] * q_stride_s + offs_d[None, :]
    q_mask = offs_m[:, None] < SEQ_LEN
    q = tl.load(q_ptr, mask=q_mask, other=0.0)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n_cur = start_n + offs_n
        n_mask = offs_n_cur < SEQ_LEN

        k_ptr = K_ptr + batch * k_stride_b + head_kv * k_stride_h + offs_n_cur[:, None] * k_stride_s + offs_d[None, :]
        k = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        s += tl.dot(q, tl.trans(k))
        s *= softmax_scale

        # Apply sliding window and sink attention mask
        sliding = (offs_n_cur[None, :] <= offs_m[:, None]) & (offs_n_cur[None, :] >= offs_m[:, None] - (WINDOW_SIZE - 1))
        sink = (offs_n_cur[None, :] < SINK_SIZE) & (offs_n_cur[None, :] <= offs_m[:, None])
        mask = sliding | sink
        s = tl.where(mask, s, -float("inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        p = tl.exp(s - m_new[:, None])

        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptr = V_ptr + batch * v_stride_b + head_kv * v_stride_h + offs_n_cur[:, None] * v_stride_s + offs_d[None, :]
        v = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new

    m_i = m_i + tl.log(l_i)

    o_ptr = O_ptr + batch * o_stride_b + head_q * o_stride_h + offs_m[:, None] * o_stride_s + offs_d[None, :]
    tl.store(o_ptr, (acc / l_i[:, None]).to(O_ptr.dtype.element_ty), mask=q_mask)

    m_ptr = M_ptr + batch * m_stride_b + head_q * m_stride_h + offs_m * m_stride_s
    tl.store(m_ptr, m_i, mask=offs_m < SEQ_LEN)

@triton.jit
def _flash_attention_backward_swa_kernel(
    # In/Out Pointers
    Q_ptr, K_ptr, V_ptr, dO_ptr, M_ptr, D_ptr,
    dQ_ptr, dK_ptr, dV_ptr,
    # Strides
    q_stride_b, q_stride_h, q_stride_s,
    k_stride_b, k_stride_h, k_stride_s,
    v_stride_b, v_stride_h, v_stride_s,
    do_stride_b, do_stride_h, do_stride_s,
    m_stride_b, m_stride_h, m_stride_s,
    d_stride_b, d_stride_h, d_stride_s,
    dq_stride_b, dq_stride_h, dq_stride_s,
    dk_stride_b, dk_stride_h, dk_stride_s,
    dv_stride_b, dv_stride_h, dv_stride_s,
    # Parameters
    softmax_scale,
    BATCH_SIZE: int,
    N_Q_HEADS: int,
    N_KV_HEADS: int,
    SEQ_LEN: int,
    WINDOW_SIZE: tl.constexpr,
    SINK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    # Tile Sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // N_Q_HEADS
    head_q = pid_bh % N_Q_HEADS
    group_size = N_Q_HEADS // N_KV_HEADS
    head_kv = head_q // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_mask = offs_m < SEQ_LEN

    q_ptr = Q_ptr + batch * q_stride_b + head_q * q_stride_h + offs_m[:, None] * q_stride_s + offs_d[None, :]
    q = tl.load(q_ptr, mask=q_mask[:, None], other=0.0)

    do_ptr = dO_ptr + batch * do_stride_b + head_q * do_stride_h + offs_m[:, None] * do_stride_s + offs_d[None, :]
    do = tl.load(do_ptr, mask=q_mask[:, None], other=0.0)

    m_ptr = M_ptr + batch * m_stride_b + head_q * m_stride_h + offs_m * m_stride_s
    m_i = tl.load(m_ptr, mask=q_mask, other=0.0)

    d_ptr = D_ptr + batch * d_stride_b + head_q * d_stride_h + offs_m * d_stride_s
    d_i = tl.load(d_ptr, mask=q_mask, other=0.0)

    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n_cur = start_n + offs_n
        n_mask = offs_n_cur < SEQ_LEN

        k_ptr = K_ptr + batch * k_stride_b + head_kv * k_stride_h + offs_n_cur[:, None] * k_stride_s + offs_d[None, :]
        k = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        s_ij = tl.dot(q, tl.trans(k)) * softmax_scale

        # Apply sliding window and sink attention mask
        sliding = (offs_n_cur[None, :] <= offs_m[:, None]) & (offs_n_cur[None, :] >= offs_m[:, None] - (WINDOW_SIZE - 1))
        sink = (offs_n_cur[None, :] < SINK_SIZE) & (offs_n_cur[None, :] <= offs_m[:, None])
        mask = sliding | sink
        s_ij = tl.where(mask, s_ij, -float("inf"))

        p_ij = tl.exp(s_ij - m_i[:, None])

        v_ptr = V_ptr + batch * v_stride_b + head_kv * v_stride_h + offs_n_cur[:, None] * v_stride_s + offs_d[None, :]
        v = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)

        dp_ij = tl.dot(do, tl.trans(v))

        ds_ij = p_ij * (dp_ij - d_i[:, None])

        dq_acc += tl.dot(ds_ij.to(k.dtype), k) * softmax_scale

        dk_acc = tl.dot(tl.trans(ds_ij).to(q.dtype), q) * softmax_scale
        dk_ptr = dK_ptr + batch * dk_stride_b + head_kv * dk_stride_h + offs_n_cur[:, None] * dk_stride_s + offs_d[None, :]
        tl.atomic_add(dk_ptr, dk_acc, mask=n_mask[:, None])

        dv_acc = tl.dot(tl.trans(p_ij).to(do.dtype), do)
        dv_ptr = dV_ptr + batch * dv_stride_b + head_kv * dv_stride_h + offs_n_cur[:, None] * dv_stride_s + offs_d[None, :]
        tl.atomic_add(dv_ptr, dv_acc, mask=n_mask[:, None])

    dq_ptr = dQ_ptr + batch * dq_stride_b + head_q * dq_stride_h + offs_m[:, None] * dq_stride_s + offs_d[None, :]
    tl.store(dq_ptr, dq_acc, mask=q_mask[:, None])

class FlashSWDAWithSink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window_size, sink_size, is_causal=True, softmax_scale=None):
        assert is_causal, "Currently, only causal attention is supported"

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(q.shape[-1])

        batch, n_q_heads, seq_len, head_dim = q.shape
        _, n_kv_heads, _, _ = k.shape

        assert q.shape[0] == v.shape[0] and q.shape[2] == v.shape[2] and q.shape[3] == v.shape[3], "Query and Value shapes must be compatible except for num_heads"
        assert k.shape[0] == v.shape[0] and k.shape[1] == v.shape[1] and k.shape[2] == v.shape[2] and k.shape[3] == v.shape[3], "Key and Value shapes must be the same"
        assert head_dim <= 128, "Head dimension must be less than or equal to 128"
        assert n_q_heads % n_kv_heads == 0, "Number of query heads must be divisible by number of K/V heads"

        o = torch.empty_like(q)
        M = torch.empty((batch, n_q_heads, seq_len), device=q.device, dtype=torch.float32)


        BLOCK_M, BLOCK_N = 128, 64
        grid = (math.ceil(seq_len / BLOCK_M), batch * n_q_heads)

        _flash_attention_forward_swa_kernel[grid](
            q, k, v, o, M,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            M.stride(0), M.stride(1), M.stride(2),
            softmax_scale,
            seq_len,
            n_q_heads,
            n_kv_heads,
            WINDOW_SIZE=window_size,
            SINK_SIZE=sink_size,
            HEAD_DIM=head_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

        ctx.save_for_backward(q, k, v, o, M)
        ctx.softmax_scale = softmax_scale
        ctx.window_size = window_size
        ctx.sink_size = sink_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        softmax_scale = ctx.softmax_scale
        window_size = ctx.window_size
        sink_size = ctx.sink_size

        batch, n_q_heads, seq_len, head_dim = q.shape
        n_kv_heads = k.shape[1]

        dq = torch.empty_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        
        # TODO: Add your backward kernel here
        D = torch.sum(o * do, dim=-1, dtype=torch.float32)
        BLOCK_M, BLOCK_N = 128, 64
        grid = (math.ceil(seq_len / BLOCK_M), batch * n_q_heads)

        _flash_attention_backward_swa_kernel[grid](
            q, k, v, do, M, D,
            dq, dk, dv,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            M.stride(0), M.stride(1), M.stride(2),
            D.stride(0), D.stride(1), D.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            softmax_scale,
            batch,
            n_q_heads,
            n_kv_heads,
            seq_len,
            WINDOW_SIZE=window_size,
            SINK_SIZE=sink_size,
            HEAD_DIM=head_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None
    
def flash_swda_with_sink(q, k, v, window_size: int, sink_size: int = 0, is_causal: bool = True, scale: Optional[float] = None):
    return FlashSWDAWithSink.apply(q, k, v, window_size, sink_size, is_causal, scale)
