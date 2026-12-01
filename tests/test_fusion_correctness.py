import pytest
import torch

from mlc.frontend.fx_lower import lower
from mlc.passes.elementwise_fusion import fuse_elementwise
from mlc.passes.reduction_fusion import fuse_row
from mlc.codegen.cuda_codegen import emit_row_kernel
from mlc.runtime.nvrtc_runner import _on_device, _row_count, run_graph, run_group
from mlc.subgraphs import bias_gelu_residual, causal_softmax, residual_layernorm, residual_rmsnorm

CASES = [
    pytest.param(2, 8, 16, id="powers-of-two"),
    pytest.param(2, 7, 12, id="odd-sizes"),
]


def _examples(batch, seq, width):
    return {
        "x": torch.randn(batch, seq, width),
        "bias": torch.randn(width),
        "residual": torch.randn(batch, seq, width),
    }


def _tensor_groups(graph, shape):
    groups = fuse_elementwise(graph)
    return [group for group in groups if group[0].output.type.shape == shape]


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_bias_gelu_is_one_kernel(batch, seq, width):
    torch.manual_seed(0)
    examples = _examples(batch, seq, width)
    graph = lower(bias_gelu_residual, examples)
    big = _tensor_groups(graph, (batch, seq, width))

    assert len(big) == 1
    assert len(big[0]) > 1


def _require_cuda():
    driver = pytest.importorskip("cuda.bindings.driver")
    try:
        result = driver.cuInit(0)
    except Exception as error:
        pytest.skip(f"CUDA driver is not available: {error}")
    err = result[0] if isinstance(result, tuple) else result
    if err != driver.CUresult.CUDA_SUCCESS:
        pytest.skip(f"CUDA driver is not available: {err}")


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_bias_gelu_matches_pytorch(batch, seq, width):
    _require_cuda()
    torch.manual_seed(0)
    examples = _examples(batch, seq, width)
    graph = lower(bias_gelu_residual, examples)
    group = _tensor_groups(graph, (batch, seq, width))[0]

    got = run_group(graph, group, examples)
    ref = bias_gelu_residual(**examples)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def _rms_examples(batch, seq, width):
    return {
        "x": torch.randn(batch, seq, width),
        "residual": torch.randn(batch, seq, width),
        "gamma": torch.randn(width),
    }


def _norm_examples(batch, seq, width):
    examples = _rms_examples(batch, seq, width)
    examples["beta"] = torch.randn(width)
    return examples


def _mean_group(graph):
    groups = [group for group in fuse_row(graph) if any(node.op == "mean" for node in group)]
    assert len(groups) == 1
    return groups[0]


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_norm_uses_one_block_per_row(batch, seq, width):
    torch.manual_seed(0)
    rms = lower(residual_rmsnorm, _rms_examples(batch, seq, width))
    norm = lower(residual_layernorm, _norm_examples(batch, seq, width))
    gelu = lower(bias_gelu_residual, _examples(batch, seq, width))
    gelu_group = _tensor_groups(gelu, (batch, seq, width))[0]

    assert _row_count(_mean_group(rms)) == batch * seq
    assert _row_count(_mean_group(norm)) == batch * seq
    assert _row_count(gelu_group) is None


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_residual_rmsnorm_matches_pytorch(batch, seq, width):
    _require_cuda()
    torch.manual_seed(0)
    examples = _rms_examples(batch, seq, width)
    graph = lower(residual_rmsnorm, examples)

    got = run_group(graph, _mean_group(graph), examples)
    ref = residual_rmsnorm(**examples)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_residual_layernorm_matches_pytorch(batch, seq, width):
    _require_cuda()
    torch.manual_seed(0)
    examples = _norm_examples(batch, seq, width)
    graph = lower(residual_layernorm, examples)

    got = run_group(graph, _mean_group(graph), examples)
    ref = residual_layernorm(**examples)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_wide_row_strides_by_warp():
    torch.manual_seed(0)
    rms_graph = lower(residual_rmsnorm, _rms_examples(2, 4, 40))
    rms = emit_row_kernel(rms_graph, _mean_group(rms_graph))
    wide = lower(residual_layernorm, _norm_examples(2, 4, 40))
    layernorm = emit_row_kernel(wide, _mean_group(wide))
    small = lower(residual_rmsnorm, _rms_examples(2, 8, 16))
    short = emit_row_kernel(small, _mean_group(small))

    assert rms.count("col += 32") == 2
    assert rms.count("warp_sum(") == 2
    assert rms.count("_out[") == 1
    assert layernorm.count("col += 32") == 3
    assert layernorm.count("warp_sum(") == 3
    assert short.count("warp_sum(") == 2
    assert short.count("_out[") == 1


def _softmax_examples(batch, seq, width):
    return {
        "q": torch.randn(batch, 2, seq, width),
        "k": torch.randn(batch, 2, seq, width),
    }


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_softmax_matmul_runs_before_the_row_kernel(batch, seq, width):
    torch.manual_seed(0)
    graph = lower(causal_softmax, _softmax_examples(batch, seq, width))
    kinds = []
    for group in fuse_row(graph):
        if any(node.op == "matmul" for node in group):
            kinds.append("matmul")
            assert _on_device(group) is False
        elif _row_count(group) is not None:
            kinds.append("row")
            assert _on_device(group) is True
    assert kinds == ["matmul", "row"]


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_causal_softmax_matches_pytorch(batch, seq, width):
    _require_cuda()
    torch.manual_seed(0)
    examples = _softmax_examples(batch, seq, width)
    graph = lower(causal_softmax, examples)

    got = run_graph(graph, examples)
    ref = causal_softmax(**examples)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("batch,seq,width", CASES)
def test_run_graph_matches_single_groups(batch, seq, width):
    _require_cuda()
    torch.manual_seed(0)
    cases = [
        (bias_gelu_residual, _examples(batch, seq, width)),
        (residual_rmsnorm, _rms_examples(batch, seq, width)),
        (residual_layernorm, _norm_examples(batch, seq, width)),
    ]
    for fn, examples in cases:
        graph = lower(fn, examples)
        got = run_graph(graph, examples)
        ref = fn(**examples)
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
