import pytest
import torch

from mlc.frontend.fx_lower import lower
from mlc.ir.interpreter import interpret
from mlc.subgraphs import (
    attention,
    bias_gelu_residual,
    causal_softmax,
    mlp_epilogue,
    residual_layernorm,
    residual_rmsnorm,
    transformer_block,
)

CASES = [
    pytest.param(2, 8, 16, 2, 32, id="powers-of-two"),
    pytest.param(2, 7, 12, 3, 20, id="odd-sizes"),
]


def _match(fn, examples):
    graph = lower(fn, examples)
    got = interpret(graph, examples)
    ref = fn(**examples)

    assert got.shape == ref.shape
    assert torch.isfinite(got).all()
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_bias_gelu_residual(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _match(
        bias_gelu_residual,
        {
            "x": torch.randn(batch, seq, width),
            "bias": torch.randn(width),
            "residual": torch.randn(batch, seq, width),
        },
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_residual_layernorm(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _match(
        residual_layernorm,
        {
            "x": torch.randn(batch, seq, width),
            "residual": torch.randn(batch, seq, width),
            "gamma": torch.randn(width),
            "beta": torch.randn(width),
        },
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_residual_rmsnorm(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _match(
        residual_rmsnorm,
        {
            "x": torch.randn(batch, seq, width),
            "residual": torch.randn(batch, seq, width),
            "gamma": torch.randn(width),
        },
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_causal_softmax(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _match(
        causal_softmax,
        {
            "q": torch.randn(batch, n_heads, seq, width),
            "k": torch.randn(batch, n_heads, seq, width),
        },
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_mlp_epilogue(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _match(
        mlp_epilogue,
        {
            "x": torch.randn(batch, seq, width),
            "weights": torch.randn(width, hidden),
            "bias": torch.randn(hidden),
        },
    )


def _attention_examples(batch, seq, width, n_heads):
    return {
        "x": torch.randn(batch, seq, width),
        "w_q": torch.randn(width, width),
        "b_q": torch.randn(width),
        "w_k": torch.randn(width, width),
        "b_k": torch.randn(width),
        "w_v": torch.randn(width, width),
        "b_v": torch.randn(width),
        "w_o": torch.randn(width, width),
        "b_o": torch.randn(width),
        "n_heads": n_heads,
    }


def _block_examples(batch, seq, width, n_heads, hidden):
    examples = _attention_examples(batch, seq, width, n_heads)
    examples.update(
        {
            "w_up": torch.randn(width, hidden),
            "b_up": torch.randn(hidden),
            "w_down": torch.randn(hidden, width),
            "b_down": torch.randn(width),
            "gamma1": torch.randn(width),
            "beta1": torch.randn(width),
            "gamma2": torch.randn(width),
            "beta2": torch.randn(width),
        }
    )
    return examples


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_attention(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    examples = _attention_examples(batch, seq, width, n_heads)
    graph = lower(attention, examples)

    assert "n_heads" not in [value.name for value in graph.inputs]
    _match(attention, examples)


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_transformer_block(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    examples = _block_examples(batch, seq, width, n_heads, hidden)
    graph = lower(transformer_block, examples)

    assert "n_heads" not in [value.name for value in graph.inputs]
    _match(transformer_block, examples)


def test_n_heads_must_divide_width():
    torch.manual_seed(0)
    examples = _block_examples(2, 8, 16, 5, 32)

    with pytest.raises(ValueError, match="n_heads does not divide the width"):
        lower(transformer_block, examples)
