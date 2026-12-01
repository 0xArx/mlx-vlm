"""Verify Granite draft blocks with the target's per-token reductions."""

from ...speculative.cache_state import start_speculative_cache
from ..activations import swiglu
from ..base import create_attention_mask
from ..linear import native_batch_linear


def verify_hidden(language_model, inputs, cache):
    model = language_model.model
    transaction = start_speculative_cache(cache, inputs.shape[1])
    try:
        hidden = model.embed_tokens(inputs) * model.embedding_multiplier
        for layer, entry in zip(model.layers, cache):
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            queries, keys, values = (
                native_batch_linear(projection, normalized)
                for projection in (
                    attention.q_proj,
                    attention.k_proj,
                    attention.v_proj,
                )
            )

            attended = attention._apply_attention(
                queries,
                keys,
                values,
                create_attention_mask(hidden, entry),
                entry,
                verify=True,
            )
            hidden = hidden + native_batch_linear(attention.o_proj, attended) * (
                layer.residual_multiplier
            )
            normalized = layer.post_attention_layernorm(hidden)
            mlp = layer.mlp
            activated = swiglu(
                native_batch_linear(mlp.gate_proj, normalized),
                native_batch_linear(mlp.up_proj, normalized),
            )
            hidden = hidden + native_batch_linear(mlp.down_proj, activated) * (
                layer.residual_multiplier
            )
        return model.norm(hidden), {}, transaction
    except BaseException:
        transaction.abort()
        raise
