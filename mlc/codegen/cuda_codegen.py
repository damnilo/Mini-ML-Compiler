import math

from mlc.ir.graph import contiguous_strides
from mlc.passes.elementwise_fusion import elementwise_ops
from mlc.passes.reduction_fusion import _is_last_axis_reduction, _row_shape_kind


def emit_kernel(graph, group):

    if not group:
        raise ValueError("empty group")

    for node in group:
        if node.op not in elementwise_ops:
            raise ValueError(f"cannot emit {node.op} in an elementwise kernel")

    shape = group[0].output.type.shape

    if not shape:
        raise ValueError("kernel needs a tensor shape")
    if any(node.output.type.shape != shape for node in group):
        raise ValueError("group mixes shapes")

    producer_of, arrays, outputs = _group_io(graph, group)
    params = [f"const {ctype(value.type.dtype)}* {value.name}_in" for value in arrays]
    params += [f"{ctype(value.type.dtype)}* {value.name}_out" for value in outputs]
    params.append("int n")
    lines = [
        f'extern "C" __global__ void kernel_{outputs[0].name}({", ".join(params)}) {{',
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
        "    if (i >= n) return;",
    ]

    for value in arrays:
        index = cuda_index(shape, value.type.shape)
        lines.append(f"    {ctype(value.type.dtype)} {value.name} = {value.name}_in[{index}];")

    for node in group:
        rhs = render(node, producer_of)
        lines.append(f"    {ctype(node.output.type.dtype)} {node.output.name} = {rhs};")

    for value in outputs:
        lines.append(f"    {value.name}_out[i] = {value.name};")
    
    lines.append("}")
    
    return "\n".join(lines)


def emit_row_kernel(graph, group):

    if not group:
        raise ValueError("empty group")

    reductions = [node for node in group if node.op in ("mean", "sum", "max")]

    if not reductions:
        raise ValueError("row kernel needs a reduction")
    
    for node in reductions:
        if not _is_last_axis_reduction([node]):
            raise ValueError("row kernel only reduces the last axis")

    row_shape = reductions[0].inputs[0].type.shape
    if any(node.inputs[0].type.shape != row_shape for node in reductions):
        raise ValueError("reductions disagree on the row shape")
    
    width = row_shape[-1]

    for node in group:

        if node.op not in elementwise_ops and node.op not in ("mean", "sum", "max"):
            raise ValueError(f"cannot emit {node.op} in a row kernel")

        if _row_shape_kind(node.output.type.shape, row_shape) is None:
            raise ValueError("node shape is not part of the row")

    producer_of, arrays, outputs = _group_io(graph, group)
    rows = 1

    for dim in row_shape[:-1]:
        rows *= dim

    params = [f"const {ctype(value.type.dtype)}* {value.name}_in" for value in arrays]
    params += [f"{ctype(value.type.dtype)}* {value.name}_out" for value in outputs]
    full_arrays = [value for value in arrays if _row_coordinate(row_shape, value.type.shape) != "row"]
    
    lines = [
        _warp_helpers(any(node.op in ("mean", "sum") for node in reductions), any(node.op == "max" for node in reductions)),
        f"// launch with grid {rows} and block 32",
        f'extern "C" __global__ void kernel_{outputs[0].name}({", ".join(params)}) {{',
        "    int row = blockIdx.x;",
    ]

    for value in arrays:
        if value in full_arrays:
            continue
    
        lines.append(f"    {ctype(value.type.dtype)} {value.name} = {value.name}_in[row];")

    full_so_far = []
    for chunk, reduction in _reduction_parts(group):
        for node in _nodes_of_kind(chunk, row_shape, "reduced"):
            lines.append(f"    {_assign(node, producer_of)}")
    
        full_so_far.extend(_nodes_of_kind(chunk, row_shape, "full"))
        lines.extend(_accumulate(reduction, full_so_far, producer_of, full_arrays, row_shape, width))

    tail = _tail(group)
    for node in _nodes_of_kind(tail, row_shape, "reduced"):
        lines.append(f"    {_assign(node, producer_of)}")
    
    full_so_far.extend(_nodes_of_kind(tail, row_shape, "full"))

    full_outputs = [value for value in outputs if _row_shape_kind(value.type.shape, row_shape) == "full"]
    if full_outputs:
        statements = [_assign(node, producer_of) for node in full_so_far]
        statements += [f"{value.name}_out[i] = {value.name};" for value in full_outputs]
        lines.extend(_column_loop(statements, full_arrays, row_shape, width))

    for value in outputs:
        if value in full_outputs:
            continue
    
        lines.append(f"    if (threadIdx.x == 0) {value.name}_out[row] = {value.name};")

    lines.append("}")

    return "\n".join(lines)


def _reduction_parts(group):

    chunk = []
    parts = []
    for node in group:
        if node.op in ("mean", "sum", "max"):
            parts.append((chunk, node))
            chunk = []
        else:
            chunk.append(node)
    return parts


def _tail(group):

    nodes = []
    for node in reversed(group):
        if node.op in ("mean", "sum", "max"):
            break
        nodes.append(node)
    nodes.reverse()
    return nodes


def _nodes_of_kind(nodes, row_shape, kind):

    return [node for node in nodes if _row_shape_kind(node.output.type.shape, row_shape) == kind]


def _assign(node, producer_of):

    return f"{ctype(node.output.type.dtype)} {node.output.name} = {render(node, producer_of)};"


def _accumulate(reduction, full_nodes, producer_of, full_arrays, row_shape, width):

    name = reduction.output.name
    dtype = ctype(reduction.output.type.dtype)
    src = operand(reduction.inputs[0], producer_of)
    if reduction.op == "max":
        neutral = literal(float("-inf"), reduction.output.type.dtype)
        update = f"partial_{name} = fmaxf(partial_{name}, {src});"
        reduced = f"warp_max(partial_{name})"
    else:
        neutral = literal(0, reduction.output.type.dtype)
        update = f"partial_{name} += {src};"
        reduced = f"warp_sum(partial_{name})"
    if reduction.op == "mean":
        reduced = f"{reduced} / {width}.0f"
    statements = [_assign(node, producer_of) for node in full_nodes]
    statements.append(update)
    lines = [f"    {dtype} partial_{name} = {neutral};"]
    lines.extend(_column_loop(statements, full_arrays, row_shape, width))
    lines.append(f"    {dtype} {name} = {reduced};")
    return lines


def _column_loop(statements, full_arrays, row_shape, width):

    lines = [
        f"    for (int col = threadIdx.x; col < {width}; col += 32) {{",
        f"        int i = row * {width} + col;",
    ]
    for value in full_arrays:
        index = _row_coordinate(row_shape, value.type.shape)
        lines.append(f"        {ctype(value.type.dtype)} {value.name} = {value.name}_in[{index}];")
    for statement in statements:
        lines.append(f"        {statement}")
    lines.append("    }")
    return lines


def _warp_helpers(need_sum, need_max):

    parts = []
    if need_sum:
        parts.append("\n".join([
            "__device__ float warp_sum(float value) {",
            "    #pragma unroll",
            "    for (int offset = 16; offset > 0; offset >>= 1)",
            "        value += __shfl_xor_sync(0xffffffff, value, offset);",
            "    return value;",
            "}",
        ]))

    if need_max:
        parts.append("\n".join([
            "__device__ float warp_max(float value) {",
            "    #pragma unroll",
            "    for (int offset = 16; offset > 0; offset >>= 1)",
            "        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));",
            "    return value;",
            "}",
        ]))

    return "\n".join(parts)


def _row_coordinate(row_shape, in_shape):

    if _row_shape_kind(in_shape, row_shape) == "reduced":
        return "row"

    return cuda_index(row_shape, in_shape)


def _group_io(graph, group):

    inside = {node.output.name for node in group}
    producer_of = {node.output.name: node for node in graph.nodes}
    users = {}

    for node in graph.nodes:
        for value in node.inputs:
            users.setdefault(value.name, []).append(node)

    external = []
    seen = set()

    for node in group:
        for value in node.inputs:
            if value.name in inside or value.name in seen:
                continue
            seen.add(value.name)
            external.append(value)

    output_names = {value.name for value in graph.outputs}
    outputs = []

    for node in group:
        name = node.output.name
        used_outside = any(user.output.name not in inside for user in users.get(name, []))
        if used_outside or name in output_names:
            outputs.append(node.output)
    if not outputs:
        raise ValueError("group has no output")

    arrays = []
    for value in external:
        producer = producer_of.get(value.name)
        if producer is not None and producer.op == "const":
            continue
        arrays.append(value)

    return producer_of, arrays, outputs

def render(node, producer_of):

    args = [operand(value, producer_of) for value in node.inputs]
    op = node.op

    if op == "add":
        return f"({args[0]} + {args[1]})"
    if op == "sub":
        return f"({args[0]} - {args[1]})"
    if op == "mul":
        return f"({args[0]} * {args[1]})"
    if op == "div":
        return f"({args[0]} / {args[1]})"
    if op == "pow":
        return f"powf({args[0]}, {args[1]})"
    if op == "sqrt":
        return f"sqrtf({args[0]})"
    if op == "exp":
        return f"expf({args[0]})"
    if op == "erf":
        return f"erff({args[0]})"
    if op == "rsqrt":
        return f"rsqrtf({args[0]})"
    if op in ("broadcast", "contiguous"):
        return args[0]
    if op == "tril":
        return tril_expr(args[0], node.output.type.shape, node.output.type.dtype)
    if op == "where":
        return f"({args[0]} ? {args[1]} : {args[2]})"
    
    raise ValueError(f"cannot render {op}")


def operand(value, producer_of):

    producer = producer_of.get(value.name)
    
    if producer is not None and producer.op == "const":
        return literal(producer.attrs["value"], producer.output.type.dtype)
    
    return value.name


def literal(number, dtype):

    if dtype == "bool":
        return "true" if number else "false"
    
    number = float(number)
    if math.isinf(number):
        return "-INFINITY" if number < 0 else "INFINITY"
    text = format(number, ".16g")
    if "e" not in text and "." not in text:
        text += ".0"
    return text + "f"

def ctype(dtype):

    if dtype == "float32":
        return "float"
    if dtype == "bool":
        return "bool"
    
    raise ValueError(f"cannot emit {dtype}")


def tril_expr(value, shape, dtype):

    if len(shape) < 2:
        raise ValueError("tril needs at least 2 dimensions")
    
    rows, cols = shape[-2], shape[-1]
    zero = "false" if dtype == "bool" else "0.0f"
    row = f"((i / {cols}) % {rows})"
    col = f"(i % {cols})"
    
    return f"({row} >= {col} ? {value} : {zero})"


def cuda_index(out_shape, in_shape):

    if in_shape == out_shape:
        return "i"
    if not in_shape:
        return "0"
    if len(in_shape) > len(out_shape):
        raise ValueError("input rank exceeds the kernel shape")

    padded = (1,) * (len(out_shape) - len(in_shape)) + tuple(in_shape)
    
    for out_dim, in_dim in zip(out_shape, padded):
        if in_dim != 1 and in_dim != out_dim:
            raise ValueError("input shape does not broadcast to the kernel shape")

    out_strides = contiguous_strides(out_shape)
    in_strides = contiguous_strides(in_shape)
    offset = len(out_shape) - len(in_shape)
    terms = []
    
    for dim, (out_dim, in_dim) in enumerate(zip(out_shape, padded)):
    
        if in_dim == 1:
            continue
    
        coord = f"((i / {out_strides[dim]}) % {out_dim})"
        stride = in_strides[dim - offset]
        terms.append(coord if stride == 1 else f"({coord} * {stride})")
    
    if not terms:
        return "0"
    
    return " + ".join(terms)
