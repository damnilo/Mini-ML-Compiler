import pytest
import torch

from mlc.frontend.fx_lower import lower
from mlc.ir.graph import Graph, tensor_type
from mlc.ir.interpreter import interpret
from mlc.passes.cleanup import cse, dce, fold
from mlc.subgraphs import bias_gelu_residual, transformer_block

CASES = [
    pytest.param(2, 8, 16, 2, 32, id="powers-of-two"),
    pytest.param(2, 7, 12, 3, 20, id="odd-sizes"),
]


def test_dce_drops_unused_nodes():
    graph = Graph()
    x = graph.add_input(tensor_type((2, 4)), "x")
    graph.const(1.0)
    graph.emit("exp", [x], x.type)
    graph.set_output(graph.emit("add", [x, x], x.type))
    data = torch.randn(2, 4)
    before = len(graph.nodes)
    ref = interpret(graph, {"x": data})

    dce(graph)

    assert len(graph.nodes) < before
    assert [node.op for node in graph.nodes] == ["add"]
    assert torch.equal(interpret(graph, {"x": data}), ref)


def test_cse_merges_identical_nodes():
    graph = Graph()
    x = graph.add_input(tensor_type((2, 4)), "x")
    graph.emit("add", [x, x], x.type)
    second = graph.emit("add", [x, x], x.type)
    graph.set_output(graph.emit("exp", [second], x.type))
    data = torch.randn(2, 4)
    before = len(graph.nodes)
    ref = interpret(graph, {"x": data})

    cse(graph)

    assert len(graph.nodes) < before
    assert [node.op for node in graph.nodes] == ["add", "exp"]
    assert graph.nodes[1].inputs[0].name == graph.nodes[0].output.name
    assert torch.allclose(interpret(graph, {"x": data}), ref)


def test_fold_removes_add_zero_and_mul_one():
    graph = Graph()
    x = graph.add_input(tensor_type((2, 4)), "x")
    zero = graph.emit("broadcast", [graph.const(0.0)], tensor_type((2, 4)), {"shape": (2, 4)})
    one = graph.emit("broadcast", [graph.const(1.0)], tensor_type((2, 4)), {"shape": (2, 4)})
    added = graph.emit("add", [x, zero], x.type)
    graph.set_output(graph.emit("mul", [added, one], x.type))
    data = torch.randn(2, 4)
    before = len(graph.nodes)

    fold(graph)

    ops = [node.op for node in graph.nodes]
    assert len(graph.nodes) < before
    assert "add" not in ops
    assert "mul" not in ops
    assert graph.outputs[0].name == "x"
    assert torch.equal(interpret(graph, {"x": data}), data)


def test_fold_adds_two_constants():
    graph = Graph()
    graph.set_output(graph.emit("add", [graph.const(2.0), graph.const(3.0)], tensor_type(())))

    fold(graph)

    assert graph.nodes[-1].op == "const"
    assert graph.nodes[-1].attrs["value"] == 5
    assert graph.outputs[0].name == graph.nodes[-1].output.name
    assert interpret(graph, {}).item() == 5


def _block_examples(batch, seq, width, n_heads, hidden):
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
        "w_up": torch.randn(width, hidden),
        "b_up": torch.randn(hidden),
        "w_down": torch.randn(hidden, width),
        "b_down": torch.randn(width),
        "gamma1": torch.randn(width),
        "beta1": torch.randn(width),
        "gamma2": torch.randn(width),
        "beta2": torch.randn(width),
        "n_heads": n_heads,
    }


def _passes_match(fn, examples):
    graph = lower(fn, examples)
    ref = fn(**examples)
    dce(graph)
    cse(graph)
    fold(graph)
    got = interpret(graph, examples)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_passes_keep_bias_gelu(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _passes_match(
        bias_gelu_residual,
        {
            "x": torch.randn(batch, seq, width),
            "bias": torch.randn(width),
            "residual": torch.randn(batch, seq, width),
        },
    )


@pytest.mark.parametrize("batch,seq,width,n_heads,hidden", CASES)
def test_passes_keep_transformer_block(batch, seq, width, n_heads, hidden):
    torch.manual_seed(0)
    _passes_match(transformer_block, _block_examples(batch, seq, width, n_heads, hidden))
