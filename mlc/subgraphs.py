import torch
import torch.nn.functional as F


def bias_gelu_residual(x, bias, residual):
    return F.gelu(x + bias) + residual


def residual_layernorm(x, residual, gamma, beta, eps=1e-5):
    y = x + residual
    return F.layer_norm(y, (y.shape[-1],), gamma, beta, eps)


def residual_rmsnorm(x, residual, gamma, eps=1e-5):
    y = x + residual
    rms = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + eps)
    return gamma * y / rms


def causal_softmax(q, k):
    scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)

    allowed = torch.tril(torch.ones_like(scores, dtype=torch.bool))
    scores = scores.masked_fill(~allowed, float("-inf"))
    
    return F.softmax(scores, dim=-1)


def mlp_epilogue(x, weights, bias):
    return F.gelu(x @ weights + bias)


def attention(x, w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o, n_heads):
    q = _split_heads(x @ w_q + b_q, n_heads)
    k = _split_heads(x @ w_k + b_k, n_heads)
    v = _split_heads(x @ w_v + b_v, n_heads)
    context = causal_softmax(q, k) @ v
    return _merge_heads(context) @ w_o + b_o


def transformer_block(
    x,
    w_q, b_q,
    w_k, b_k,
    w_v, b_v,
    w_o, b_o,
    w_up, b_up,
    w_down, b_down,
    gamma1, beta1,
    gamma2, beta2,
    n_heads,
    eps=1e-5,
):
    d = x.shape[-1]
    h = F.layer_norm(x, (d,), gamma1, beta1, eps)
    x = x + attention(h, w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o, n_heads)
    h = F.layer_norm(x, (d,), gamma2, beta2, eps)
    h = mlp_epilogue(h, w_up, b_up)
    h = h @ w_down + b_down
    return x + h


def _split_heads(t, n_heads):
    b, seq, d = t.shape
    d_head = d // n_heads
    return t.view(b, seq, n_heads, d_head).transpose(1, 2)


def _merge_heads(t):
    b, n_heads, seq, d_head = t.shape
    return t.transpose(1, 2).contiguous().view(b, seq, n_heads * d_head)
