"""Short-block attention must preserve the target's one-token reductions."""

import mlx.core as mx
import pytest

from mlx_vlm.models import attention_verifier as attention

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal attention kernels"
)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length,heads,dims", [(2, 8, 64), (4, 16, 128), (8, 8, 256)])
@pytest.mark.parametrize("layout", ["cache_slice", "transposed", "head_dim_strided"])
def test_block_matches_independent_decode(dtype, length, heads, dims, layout):
    mx.random.seed(42)
    batch, kv_heads, prefix = 2, 4, 4096
    total = prefix + length
    q = mx.random.normal((batch, heads, length, dims)).astype(dtype)

    def values():
        if layout == "cache_slice":
            return mx.random.normal((batch, kv_heads, total + 11, dims)).astype(dtype)[
                :, :, :total
            ]
        if layout == "transposed":
            return (
                mx.random.normal((batch, total, kv_heads, dims))
                .astype(dtype)
                .transpose(0, 2, 1, 3)
            )
        return (
            mx.random.normal((batch, kv_heads, dims, total))
            .astype(dtype)
            .swapaxes(2, 3)
        )

    k, v = values(), values()
    positions = mx.arange(total)
    # Different left padding in each row, plus causal masking of future drafts.
    mask = (positions[None, None, None, :] >= mx.array([0, 7])[:, None, None, None]) & (
        positions[None, None, None, :]
        <= (prefix + mx.arange(length))[None, None, :, None]
    )
    scale = dims**-0.5
    actual = attention.decode_attention_block(q, k, v, scale=scale, mask=mask)
    if actual is None:
        pytest.skip("this GPU declines the block kernel")
    expected = mx.concatenate(
        [
            mx.fast.scaled_dot_product_attention(
                mx.contiguous(q[:, :, i : i + 1]),
                k[:, :, : prefix + i + 1],
                v[:, :, : prefix + i + 1],
                scale=scale,
                mask=mask[..., i : i + 1, : prefix + i + 1],
            )
            for i in range(length)
        ],
        axis=2,
    )
    mx.eval(actual, expected)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("mask", [None, "causal", "broadcast", "per_head"])
def test_block_mask_broadcasting(mask):
    mx.random.seed(11)
    q = mx.random.normal((2, 16, 4, 128)).astype(mx.bfloat16)
    k = mx.random.normal((2, 4, 4100, 128)).astype(mx.bfloat16)
    v = mx.random.normal(k.shape).astype(k.dtype)
    per_head = mask == "per_head"
    if mask in ("broadcast", "per_head"):
        mask = mx.arange(4100)[None, :] <= (4096 + mx.arange(4))[:, None]
        if isinstance(mask, mx.array) and mask.ndim == 2:
            mask = mask[None, None]
        if per_head:
            mask = mx.broadcast_to(mask, (2, 16, 4, 4100))
    expected = attention.decode_attention_block(q, k, v, scale=1 / 128, mask="causal")
    actual = attention.decode_attention_block(q, k, v, scale=1 / 128, mask=mask)
    if actual is None or expected is None:
        pytest.skip("this GPU declines the block kernel")
    assert mx.array_equal(actual, expected).item()


def test_block_declines_mixed_plans_and_rejected_pipeline(monkeypatch):
    q = mx.zeros((1, 16, 4, 128), mx.bfloat16)
    k = v = mx.zeros((1, 4, 4100, 128), mx.bfloat16)
    monkeypatch.setattr(
        attention, "vector_plan", lambda n, *_: ("two_pass", 64 + n % 2 * 64)
    )
    assert attention.decode_attention_block(q, k, v, scale=1, mask=None) is None
    monkeypatch.setattr(attention, "vector_plan", lambda *_: ("two_pass", 64))
    launches = []

    def reject(**kwargs):
        launches.append(True)
        raise ValueError("unsupported threadgroup size")

    monkeypatch.setattr(attention, "_block_kernel", lambda: reject)
    monkeypatch.setattr(attention, "LAUNCHABLE", {})
    for _ in range(2):
        assert attention.decode_attention_block(q, k, v, scale=1, mask=None) is None
    assert len(launches) == 1
