import pytest
import torch
import torch.nn.functional as F

from mlc.subgraphs import (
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


def _check(y, shape):
    assert y.shape == shape
    assert torch.isfinite(y).all()


def _block_args(batch, seq, width, n_heads, hidden):
    def weight(*shape):
        return torch.randn(*shape)

    return (
        torch.randn(batch, seq, width),
        weight(width, width),
        weight(width),
        weight(width, width),
        weight(width),
        weight(width, width),
        weight(width),
        weight(width, width),
        weight(width),
        weight(width, hidden),
        weight(hidden),
        weight(hidden, width),
        weight(width),
        weight(width),
        weight(width),
        weight(width),
        weight(width),
        n_heads,
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_bias_gelu_residual(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, width)
    bias = torch.randn(width)
    residual = torch.randn(batch, seq, width)

    y = bias_gelu_residual(x, bias, residual)

    _check(y, x.shape)
    assert torch.equal(y, bias_gelu_residual(x, bias, residual))
    assert torch.allclose(y, F.gelu(x + bias) + residual)


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_residual_layernorm(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, width)
    residual = torch.randn(batch, seq, width)
    gamma = torch.randn(width)
    beta = torch.randn(width)

    y = residual_layernorm(x, residual, gamma, beta)

    _check(y, x.shape)
    assert torch.equal(y, residual_layernorm(x, residual, gamma, beta))
    assert torch.allclose(y, F.layer_norm(x + residual, (width,), gamma, beta, 1e-5))


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_residual_rmsnorm(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, width)
    residual = torch.randn(batch, seq, width)
    gamma = torch.randn(width)
    y = x + residual
    rms = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-5)

    got = residual_rmsnorm(x, residual, gamma)

    _check(got, x.shape)
    assert torch.equal(got, residual_rmsnorm(x, residual, gamma))
    assert torch.allclose(got, gamma * y / rms)


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_causal_softmax(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    query = torch.randn(batch, n_heads, seq, width)
    key = torch.randn(batch, n_heads, seq, width)

    probs = causal_softmax(query, key)

    _check(probs, (batch, n_heads, seq, seq))
    assert torch.equal(probs, causal_softmax(query, key))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch, n_heads, seq), atol=1e-5)
    assert torch.count_nonzero(torch.triu(probs, diagonal=1)) == 0
    assert torch.allclose(probs[:, :, 0, 0], torch.ones(batch, n_heads))


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_mlp_epilogue(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, width)
    weights = torch.randn(width, hidden)
    bias = torch.randn(hidden)

    y = mlp_epilogue(x, weights, bias)

    _check(y, (batch, seq, hidden))
    assert torch.equal(y, mlp_epilogue(x, weights, bias))
    assert torch.allclose(y, F.gelu(x @ weights + bias))


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_transformer_block(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    y = transformer_block(*_block_args(batch, seq, width, n_heads, hidden))

    torch.manual_seed(0)
    again = transformer_block(*_block_args(batch, seq, width, n_heads, hidden))

    _check(y, (batch, seq, width))
    assert torch.equal(y, again)
