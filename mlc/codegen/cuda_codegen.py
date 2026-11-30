from mlc.ir.graph import contiguous_strides
from mlc.passes.elementwise_fusion import elementwise_ops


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
    
    text = format(float(number), ".16g")
    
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
