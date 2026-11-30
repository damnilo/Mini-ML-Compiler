import pytest
import torch

from mlc.frontend.fx_lower import lower
from mlc.passes.elementwise_fusion import fuse_elementwise
from mlc.runtime.nvrtc_runner import run_group
from mlc.subgraphs import bias_gelu_residual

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
