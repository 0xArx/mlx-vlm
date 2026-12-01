# Copyright © 2024 Apple Inc.
# Copyright © 2026 Neywa Labs Inc.

"""Short-block attention with the same reductions as one-token MLX SDPA."""

from functools import lru_cache

import mlx.core as mx

_REDUCE_SOURCE = r"""
    uint q_batch_head_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D_SIZE / BD;

    typedef float U;
    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const device T* part =
        partials + int(q_batch_head_idx) * BLOCKS * D_SIZE +
        int(simd_gid) * D_SIZE + int(simd_lid) * elem_per_thread;
    const device float* sump = sums + int(q_batch_head_idx) * BLOCKS;
    const device float* maxp = maxs + int(q_batch_head_idx) * BLOCKS;
    device T* optr =
        out + int(q_batch_head_idx) * D_SIZE + int(simd_gid) * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = -3.4028234663852886e38f;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, maxp[int(simd_lid) + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(maxp[int(simd_lid) + BN * b] - max_score);
        sum_exp_score += factor * sump[int(simd_lid) + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(maxp[int(simd_gid)] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(part[i]);
        }
        maxp += BN;
        sump += BN;
        part += BN * D_SIZE;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@lru_cache(maxsize=1)
def device_arch_suffix() -> str:
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return str(info.get("architecture", ""))[-1:]


def vector_blocks(seq_len: int, gqa_factor: int) -> int:
    devc = device_arch_suffix()
    n_simds = gqa_factor
    if devc == "s":
        blocks = 64
        if seq_len > 1024 and n_simds > 4:
            if seq_len <= 8192:
                blocks = 128
            elif seq_len <= 32768:
                blocks = 256
            elif seq_len <= 65536:
                blocks = 512
            else:
                blocks = 1024
        return blocks
    if devc == "d":
        blocks = 128
        if n_simds <= 2 and seq_len > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= seq_len < 65536:
                blocks = 512
            elif seq_len >= 65536:
                blocks = 1024
        return blocks
    if n_simds >= 4:
        return 64
    return 32


def vector_plan(seq_len: int, q_heads: int, kv_heads: int):
    devc = device_arch_suffix()
    if (devc in {"d", "s"} and seq_len >= 1024) or (
        kv_heads < q_heads and seq_len >= 4096
    ):
        return ("two_pass", vector_blocks(seq_len, q_heads // kv_heads))
    return ("one_pass", 0)


@lru_cache(maxsize=None)
def reduce_kernel(dtype, v_size, blocks):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"sdpa_vector_reduce_{dtype_name}_v{v_size}_b{blocks}",
        input_names=["partials", "sums", "maxs"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_REDUCE_SOURCE,
    )


# Metal limits threads per compiled pipeline. Probe once: a legal device-level
# group size can still exceed the limit of a register-heavy reduction.
LAUNCHABLE = {}


def try_launch(key, launch):
    """Run ``launch()``, or return None if this GPU rejects that launch.

    ``key`` must capture everything that determines the compiled pipeline (the
    kernel and its template arguments), so the verdict is cached per pipeline
    rather than per call.
    """
    verdict = LAUNCHABLE.get(key)
    if verdict is False:
        return None
    try:
        outputs = launch()
        if verdict is None:
            # First use of this pipeline: force it now so an illegal
            # threadgroup surfaces here instead of at the caller's next eval.
            mx.eval(outputs)
            LAUNCHABLE[key] = True
        return outputs
    except ValueError:
        LAUNCHABLE[key] = False
        return None


_BLOCK_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const uint3 tptg = threads_per_threadgroup;
    const uint3 tidtg = thread_position_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    const float scale = scale_value;
    const size_t k_head_stride = keys_strides[1], k_seq_stride = keys_strides[2];
    const size_t v_head_stride = values_strides[1], v_seq_stride = values_strides[2];
    const int mask_kv_seq_stride = bmask_strides[3];
    const int mask_q_seq_stride = bmask_strides[2];
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = V / BD;

    typedef float U;

    thread U q[qk_per_thread];
    thread U o[v_per_thread] = {0};

    // Adjust positions
    const int kv_head_idx = tid.x;
    const int batch_idx = tid.y;
    const int block_idx = tid.z;
    const int gqa_factor = tptg.y;
    const int q_seq_len = tptg.z;
    const int q_seq_idx = tidtg.z;
    const int N = keys_shape[2] - q_seq_len + q_seq_idx + 1;
    const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
    const int num_kv_heads = tpg.x;
    const int num_q_heads = num_kv_heads * gqa_factor;
    const int q_batch_head_idx = (batch_idx * num_q_heads + q_head_idx);
    const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;
    const int q_offset = o_offset;

    queries += q_offset * D + simd_lid * qk_per_thread;

    keys += batch_idx * keys_strides[0] + kv_head_idx * k_head_stride +
        block_idx * k_seq_stride + simd_lid * qk_per_thread * keys_strides[3];
    values += batch_idx * values_strides[0] + kv_head_idx * v_head_stride +
        block_idx * v_seq_stride + simd_lid * v_per_thread * values_strides[3];
    partials += o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
    bmask += batch_idx * (bmask_shape[0] == 1 ? 0 : bmask_strides[0]) +
        q_head_idx * (bmask_shape[1] == 1 ? 0 : bmask_strides[1]) +
        block_idx * mask_kv_seq_stride + q_seq_idx * mask_q_seq_stride;

    sums += o_offset * blocks + block_idx;
    maxs += o_offset * blocks + block_idx;

    // Read the query
    for (int i = 0; i < qk_per_thread; i++) {
      q[i] = static_cast<U>(scale) * queries[i];
    }

    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    const int stride_k_tok = blocks * int(k_seq_stride);
    const int stride_v_tok = blocks * int(v_seq_stride);
    const int stride_mask_tok =
        blocks * mask_kv_seq_stride;

    // For each key
    int i = block_idx;
    for (; i + (TK - 1) * blocks < N; i += blocks * TK) {
      // Prefetch: issue all TK K/V loads first so the HW can overlap them.
      T k_reg[TK][qk_per_thread];
      T v_reg[TK][v_per_thread];
      for (int t = 0; t < TK; t++) {
        const device T* kp = keys + t * stride_k_tok;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = kp[j * keys_strides[3]];
        }
      }
      for (int t = 0; t < TK; t++) {
        const device T* vp = values + t * stride_v_tok;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = vp[j * values_strides[3]];
        }
      }

      for (int t = 0; t < TK; t++) {
        bool use_key = bmask[t * stride_mask_tok];
        if (use_key) {
          U score = 0;
          for (int j = 0; j < qk_per_thread; j++) {
            score += q[j] * static_cast<U>(k_reg[t][j]);
          }
          score = simd_sum(score);

          U new_max = max(max_score, score);
          U factor = fast::exp(max_score - new_max);
          U exp_score = fast::exp(score - new_max);
          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + exp_score;
          for (int j = 0; j < v_per_thread; j++) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
          }
        }
      }

      keys += TK * stride_k_tok;
      values += TK * stride_v_tok;
      bmask += TK * stride_mask_tok;

    }

    // Tail (fewer than TK remaining keys)
    for (; i < N; i += blocks) {
      bool use_key = bmask[0];
      if (use_key) {
        // Compute the i-th score
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += q[j] * keys[j * keys_strides[3]];
        }
        score = simd_sum(score);

        // Update the accumulators
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);

        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        // Update the output accumulator
        for (int j = 0; j < v_per_thread; j++) {
          o[j] = o[j] * factor + exp_score * values[j * values_strides[3]];
        }
      }

      // Move the pointers to the next kv
      keys += stride_k_tok;
      values += stride_v_tok;
      bmask += stride_mask_tok;

    }

    // Write the sum and max and outputs
    if (simd_lid == 0) {
      sums[0] = sum_exp_score;
      maxs[0] = max_score;
    }

    for (int i = 0; i < v_per_thread; i++) {
      partials[i] = static_cast<T>(o[i]);
    }
"""


@lru_cache(maxsize=1)
def _block_kernel():
    return mx.fast.metal_kernel(
        name="decode_equivalent_attention_block",
        input_names=["queries", "keys", "values", "bmask", "scale_value"],
        output_names=["partials", "sums", "maxs"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_BLOCK_SOURCE,
        ensure_row_contiguous=False,
    )


def decode_attention_block(queries, keys, values, *, scale, mask):
    """Return a fused decode-equivalent block, or None for the ordinary fallback."""
    if (
        not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or not all(
            isinstance(a, mx.array) and a.ndim == 4 for a in (queries, keys, values)
        )
        or queries.dtype not in (mx.bfloat16, mx.float16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
    ):
        return None
    batch, heads, length, dims = queries.shape
    kv_heads = keys.shape[1]
    if (
        kv_heads == 0
        or heads == 0
        or keys.shape[2] < length
        or batch == 0
        or not 2 <= length <= 8
        or heads % kv_heads
        or 32 * (heads // kv_heads) * length > 1024
        or dims not in (64, 96, 128, 256)
        or keys.shape[:2] != values.shape[:2]
        or keys.shape[0] != batch
        or keys.shape[-1] != dims
        or values.shape[-1] != dims
        or keys.shape[2] != values.shape[2]
    ):
        return None
    prefix = keys.shape[2] - length
    plans = {vector_plan(prefix + i + 1, heads, kv_heads) for i in range(length)}
    if len(plans) != 1:
        return None
    mode, blocks = plans.pop()
    if mode != "two_pass":
        return None
    if not isinstance(mask, mx.array):
        if mask is not None and mask != "causal":
            return None
        mask = (
            mx.arange(keys.shape[2])[None, :] <= (prefix + mx.arange(length))[:, None]
        )[None, None]
    elif mask.ndim == 2:
        mask = mask[None, None]
    if (
        mask.dtype != mx.bool_
        or mask.ndim != 4
        or mask.shape[0] not in (1, batch)
        or mask.shape[1] not in (1, heads)
        or mask.shape[2:] != (length, keys.shape[2])
    ):
        return None
    gqa = heads // kv_heads
    signature = (queries.dtype, dims, gqa, length, blocks)
    partials = try_launch(
        ("block", *signature),
        lambda: _block_kernel()(
            inputs=[
                mx.contiguous(queries),
                keys,
                values,
                mask,
                mx.array(scale, mx.float32),
            ],
            template=[
                ("T", queries.dtype),
                ("D", dims),
                ("V", dims),
                ("TK", 4),
                ("blocks", blocks),
            ],
            grid=(32 * kv_heads, gqa * batch, length * blocks),
            threadgroup=(32, gqa, length),
            output_shapes=[
                (batch, heads, length, blocks, dims),
                (batch, heads, length, blocks),
                (batch, heads, length, blocks),
            ],
            output_dtypes=[queries.dtype, mx.float32, mx.float32],
        ),
    )
    if partials is None:
        return None
    output = try_launch(
        ("block_reduce", queries.dtype, dims, blocks),
        lambda: reduce_kernel(queries.dtype, dims, blocks)(
            inputs=partials,
            template=[("T", queries.dtype), ("D_SIZE", dims), ("BLOCKS", blocks)],
            grid=(1024, batch * heads * length, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        ),
    )
    return None if output is None else output[0]
