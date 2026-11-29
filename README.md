# Mini ML Compiler

A small compiler for a fixed set of Transformer subgraphs. A PyTorch function is traced with `torch.fx`, lowered into a typed SSA graph, and executed by a reference interpreter. The interpreter matches PyTorch within `1e-5` (absolute and relative) on FP32.

Shapes covered by the tests are `(batch=2, seq=8, width=16)` and `(batch=2, seq=7, width=12)`.

## Pipeline

```text
PyTorch function
      │
      ▼
torch.fx.symbolic_trace
      │
      ▼
mlc.frontend.fx_lower.lower    SSA graph of primitive ops
      │
      ▼
mlc.ir.interpreter.interpret   runs the graph on real tensors
```

`Graph` stores the program. Each result is an SSA value (`v0`, `v1`, ...) with a static `TensorType` (shape, dtype, strides). `lower` is the only place that decomposes larger ops. GELU becomes the erf formula, LayerNorm and RMSNorm become mean / square / sqrt chains, and softmax subtracts the max before `exp`. `n_heads` stays a Python int and is used only to compute view sizes. `eps` is a scalar constant in the graph.

## Subgraphs

| Function | What it computes |
|---|---|
| `bias_gelu_residual` | `gelu(x + bias) + residual` |
| `residual_layernorm` | LayerNorm of `x + residual` |
| `residual_rmsnorm` | RMSNorm of `x + residual` |
| `causal_softmax` | Scaled dot-product scores with a causal mask |
| `mlp_epilogue` | `gelu(x @ weights + bias)` |
| `transformer_block` | Pre-norm block: attention, then the MLP, each added back to the residual |

`attention` is the head-split path used by the block: project Q, K, and V, run `causal_softmax`, then merge the heads.

## Layout

```text
mlc/
├── subgraphs.py            # the PyTorch functions above
├── ir/
│   ├── graph.py            # TensorType, Value, Node, Graph
│   └── interpreter.py      # execute a graph with PyTorch
└── frontend/
    └── fx_lower.py         # torch.fx trace → Graph
tests/
├── test_transformer_subgraphs.py   # the PyTorch functions themselves
└── test_ir.py                      # lower → interpret vs PyTorch
```

## Run the tests

Python 3.10 or newer. CI uses 3.11.

```powershell
pip install -e ".[dev]"
python -m pytest
```

Run the tests from the repository root. `pytest` puts that root on the import path. Running a test file with `python tests\test_ir.py` does not, and `import mlc` fails.
