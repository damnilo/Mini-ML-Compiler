# Mini ML Compiler

[![tests](https://github.com/damnilo/Mini-ML-Compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/damnilo/Mini-ML-Compiler/actions/workflows/ci.yml)

A small compiler for a fixed set of Transformer subgraphs. A PyTorch function is traced with `torch.fx`, lowered into a typed SSA graph, cleaned up, fused into groups, and either executed by a reference interpreter or emitted as CUDA C++ source, compiled at run time with NVRTC and launched through the CUDA driver API. The interpreter matches PyTorch within `1e-5` (absolute and relative) on FP32. The CUDA path is tested against PyTorch within `1e-4`.

Shapes covered by the tests are `(batch=2, seq=8, width=16)` and `(batch=2, seq=7, width=12)`, plus a width-40 row to exercise the strided row loop.

## Pipeline

```text
PyTorch function
      │
      ▼
torch.fx.symbolic_trace
      │
      ▼
mlc.frontend.fx_lower.lower        SSA graph of primitive ops (typed values)
      │
      ├──► mlc.ir.interpreter.interpret      reference execution on PyTorch tensors
      │
      ▼
mlc.passes.cleanup                 dce, cse, fold (constant folding and identities)
      │
      ▼
mlc.passes.elementwise_fusion      group same-shape elementwise nodes
mlc.passes.reduction_fusion        grow a group around a last-axis mean / sum / max
      │
      ▼
mlc.codegen.cuda_codegen           one CUDA C++ kernel source per group
      │
      ▼
mlc.runtime.nvrtc_runner           NVRTC compile → PTX → driver launch → copy back
```

`Graph` stores the program. Each result is an SSA value (`v0`, `v1`, ...) with a static `TensorType` (shape, dtype, strides). `lower` is the only place that decomposes larger ops. GELU becomes the erf formula, LayerNorm and RMSNorm become mean / square / sqrt chains, and softmax subtracts the max before `exp`. `n_heads` stays a Python int and is used only to compute view sizes. `eps` is a scalar constant in the graph. `mlc.passes.verifier.verify` checks that names are defined once and before use, that outputs exist, and that op shapes and dtypes are consistent.

## Passes

| Pass | File | What it does |
|---|---|---|
| `dce` | `passes/cleanup.py` | Drops nodes the outputs do not depend on |
| `cse` | `passes/cleanup.py` | Merges nodes with the same op, inputs, attributes and type |
| `fold` | `passes/cleanup.py` | Folds `float32` arithmetic on constants and removes `x + 0`, `x - 0`, `x * 1`, `x / 1` and `x * 0` |
| `fuse_elementwise` | `passes/elementwise_fusion.py` | Merges a node into its producer's group when both are elementwise ops with the same output shape and the merge does not create a cycle |
| `fuse_row` | `passes/reduction_fusion.py` | Starts from a last-axis `mean`, `sum` or `max` and pulls in connected elementwise groups that are full-row or per-row shaped, so a normalization becomes one group |

The cleanup passes are called one by one (see `tests/test_passes.py`). `run_graph` in the runtime calls `fuse_row` and does not run them for you.

## CUDA code generation

`emit_kernel` and `emit_row_kernel` in `mlc/codegen/cuda_codegen.py` turn a fused group into the source of one `extern "C" __global__` kernel.

- **Elementwise groups** get one thread per output element (block size 256). Inputs that broadcast are read through an index computed from the output index, scalar constants are inlined as literals, and values that never leave the group stay in registers.
- **Row groups** (a group with a last-axis reduction) get one block of 32 threads per row. Each thread strides over the row (`col += 32`), partial results are combined with a `__shfl_xor_sync` warp reduction, and the same kernel then runs the elementwise tail. A LayerNorm kernel therefore contains three reductions in one launch.
- Ops that are not elementwise or last-axis reductions, such as `matmul`, are not emitted as CUDA. `run_graph` runs those groups with the interpreter.

### Example: `residual_rmsnorm`

`residual_rmsnorm(x, residual, gamma)` computes `gamma * y / sqrt(mean(y ** 2) + eps)` with `y = x + residual`. For shape `(2, 8, 16)` it lowers to a single fused group, and `emit_row_kernel` produces this source (output of the code in this repository, launched with grid 16 and block 32):

```cuda
__device__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}
// launch with grid 16 and block 32
extern "C" __global__ void kernel_v12(const float* x_in, const float* residual_in, const float* gamma_in, float* v12_out) {
    int row = blockIdx.x;
    float partial_v5 = 0.0f;
    for (int col = threadIdx.x; col < 16; col += 32) {
        int i = row * 16 + col;
        float x = x_in[i];
        float residual = residual_in[i];
        float gamma = gamma_in[((i / 1) % 16)];
        float v1 = (x + residual);
        float v3 = 2.0f;
        float v4 = powf(v1, v3);
        partial_v5 += v4;
    }
    float v5 = warp_sum(partial_v5) / 16.0f;
    float v6 = 1e-05f;
    float v7 = (v5 + v6);
    float v8 = sqrtf(v7);
    for (int col = threadIdx.x; col < 16; col += 32) {
        int i = row * 16 + col;
        float x = x_in[i];
        float residual = residual_in[i];
        float gamma = gamma_in[((i / 1) % 16)];
        float v1 = (x + residual);
        float v3 = 2.0f;
        float v4 = powf(v1, v3);
        float v9 = gamma;
        float v10 = (v9 * v1);
        float v11 = v8;
        float v12 = (v10 / v11);
        v12_out[i] = v12;
    }
}
```

The squared sum is recomputed in the second loop instead of being stored, which keeps the kernel free of shared memory and global temporaries.

To reproduce it:

```python
import torch
from mlc.frontend.fx_lower import lower
from mlc.passes.reduction_fusion import fuse_row
from mlc.codegen.cuda_codegen import emit_row_kernel
from mlc.subgraphs import residual_rmsnorm

examples = {"x": torch.randn(2, 8, 16), "residual": torch.randn(2, 8, 16), "gamma": torch.randn(16)}
graph = lower(residual_rmsnorm, examples)
group = next(g for g in fuse_row(graph) if any(n.op == "mean" for n in g))
print(emit_row_kernel(graph, group))
```

## Running on a GPU

`mlc/runtime/nvrtc_runner.py` compiles the emitted source with NVRTC for the compute capability of device 0, caches the loaded function by a hash of the source, allocates device buffers, launches the kernel and copies the result back.

```python
from mlc.runtime.nvrtc_runner import run_graph

out = run_graph(graph, examples)   # fused groups on the GPU, the rest on the interpreter
```

This needs an NVIDIA GPU, the driver, and the CUDA Python bindings (`cuda.bindings`, from the `cuda-python` package). They are not installed by `pip install -e ".[dev]"`. Without them the CUDA tests are skipped.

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
├── frontend/
│   └── fx_lower.py         # torch.fx trace → Graph
├── passes/
│   ├── verifier.py         # graph checks
│   ├── cleanup.py          # dce, cse, fold
│   ├── elementwise_fusion.py
│   └── reduction_fusion.py
├── codegen/
│   └── cuda_codegen.py     # fused group → CUDA C++ source
└── runtime/
    └── nvrtc_runner.py     # NVRTC compile, launch, run_graph
tests/
├── test_transformer_subgraphs.py   # the PyTorch functions themselves
├── test_ir.py                      # lower → interpret vs PyTorch
├── test_passes.py                  # dce, cse, fold, and that they keep results
└── test_fusion_correctness.py      # fusion grouping, generated kernels vs PyTorch
```

## Tests

- `test_ir.py` lowers every subgraph and compares the interpreter with PyTorch (`1e-5`).
- `test_passes.py` checks each cleanup pass and that `dce`, `cse` and `fold` keep the results of `bias_gelu_residual` and `transformer_block`.
- `test_fusion_correctness.py` checks the grouping (GELU with bias and residual is one kernel, RMSNorm and LayerNorm use one block per row, the causal-softmax matmul runs before the row kernel, a width-40 row is strided by the warp) and, when a GPU is available, that the generated kernels and `run_graph` match PyTorch within `1e-4`.

The GPU tests skip themselves when the CUDA driver or the bindings are missing. GitHub Actions runs on a machine without a GPU, so CI covers the lowering, the passes and the generated source, not the kernel results.

## Run the tests

Python 3.10 or newer. CI uses 3.11.

```powershell
pip install -e ".[dev]"
python -m pytest
```

Run the tests from the repository root. `pytest` puts that root on the import path. Running a test file with `python tests\test_ir.py` does not, and `import mlc` fails.

## Limits

- Only the subgraphs and ops listed above are supported, in FP32 (plus `bool` masks).
- `matmul` and other non-elementwise ops are not generated as CUDA.
- Every launch copies its inputs to the device and the result back to the host, and allocates its buffers per call.
- There is no autotuning and no performance comparison against PyTorch or `torch.compile` yet, so this README makes no speed claims.
