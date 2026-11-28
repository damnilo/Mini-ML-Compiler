
import torch
from mlc.ir.graph import Graph, TensorType, Value, tensor_type


def op_name(fx_node):

    if isinstance(fx_node.target, str):
        return fx_node.target

    return fx_node.target.__name__

def resolve(graph, env, arg):

    if isinstance(arg, torch.fx.Node):
        return env[arg]

    if isinstance(arg, tuple):
        return tuple(resolve(graph, env, item) for item in arg)

    if isinstance(arg, (int, float)):
        return graph.const(arg)

    raise ValueError(f"cannot lower {arg!r}")

def broadcast_shapes(a, b):

    a = list(a)
    b = list(b)

    while len(a) < len(b):
        a.insert(0, 1)

    while len(b) < len(a):
        b.insert(0, 1)

    ret = []

    for i, j in zip(a, b):

        if i == j or i == 1 or j == 1:
            ret.append(max(i, j))
        else:
            raise ValueError("Common shape error")

    return tuple(ret)

def common_shape(left, right):

    return broadcast_shapes(left.type.shape, right.type.shape)

def lower(fn, examples):

    traced = torch.fx.symbolic_trace(fn)
    graph = Graph()
    env = {}

    for fx_node in traced.graph.nodes:

        if fx_node.op == "placeholder":
            env[fx_node] = lower_input(graph, fx_node, examples)

        if fx_node.op in ("call_function", "call_method"):
            env[fx_node] = lower_call(graph, fx_node, env)

        if fx_node.op == "output":
            graph.set_output(env[fx_node.args[0]])

    return graph

def lower_input(graph, fx_node, examples):

    if fx_node.target in examples:
        value = examples[fx_node.target]
    elif fx_node.args:
        value = fx_node.args[0]
    else:
        raise ValueError(f"missing example for {fx_node.target}")

    if isinstance(value, torch.Tensor):
        return graph.add_input(tensor_type(tuple(value.shape)), fx_node.target)

    if isinstance(value, int):
        return value

    return graph.const(value)

def lower_call(graph, fx_node, env):

    name = op_name(fx_node)

    if name == "getattr" and fx_node.args[1] == "shape":
        return ("shape", env[fx_node.args[0]])

    if name == "getitem" and isinstance(env[fx_node.args[0]], tuple):
        _, value = env[fx_node.args[0]]
        return value.type.shape[fx_node.args[1]]

    if name == "view":
        sizes = [dimension(env, arg) for arg in fx_node.args[1:]]
        return emit_view(graph, resolve(graph, env, fx_node.args[0]), sizes)

    args = [resolve(graph, env, arg) for arg in fx_node.args]

    if name == "add":
        return emit_binary(graph, "add", args[0], args[1])
    if name == "sub":
        return emit_binary(graph, "sub", args[0], args[1])
    if name == "mul":
        if isinstance(args[0], int) and isinstance(args[1], int):
            return args[0] * args[1]
        return emit_binary(graph, "mul", args[0], args[1])
    if name == "floordiv":
        if isinstance(args[0], int) and isinstance(args[1], int):
            if args[1] == 0 or args[0] % args[1] != 0:
                raise ValueError("n_heads does not divide the width")
            return args[0] // args[1]
        raise ValueError("floordiv needs two known sizes")
    if name in ("div", "truediv"):
        return emit_binary(graph, "div", args[0], args[1])
    if name == "pow":
        if isinstance(args[0], (int, float)):
            return graph.const(float(args[0]) ** float(fx_node.args[1]))
        return emit_binary(graph, "pow", args[0], args[1])
    if name == "sqrt":
        return emit_unary(graph, "sqrt", args[0])
    if name == "exp":
        return emit_unary(graph, "exp", args[0])
    if name == "ones_like":
        return lower_ones_like(graph, args[0], fx_node.kwargs.get("dtype"))
    if name == "tril":
        return graph.emit("tril", [args[0]], args[0].type)
    if name == "invert":
        return emit_where(
            graph,
            args[0],
            graph.const(False, "bool"),
            graph.const(True, "bool"),
        )
    if name in ("sum", "mean"):
        return emit_axis(graph, name, args[0], fx_node.kwargs.get("dim"), fx_node.kwargs.get("keepdim", False))
    if name == "matmul":
        return emit_matmul(graph, args[0], args[1])
    if name == "masked_fill":
        return emit_where(graph, args[1], args[2], args[0])
    if name == "transpose":
        return emit_transpose(graph, args[0], fx_node.args[1], fx_node.args[2])
    if name == "contiguous":
        return graph.emit(
            "contiguous",
            [args[0]],
            tensor_type(args[0].type.shape, args[0].type.dtype),
        )
    if name == "gelu":
        return lower_gelu(graph, args[0])
    if name == "rms_norm":
        gamma = resolve(graph, env, fx_node.kwargs["weight"])
        eps = resolve(graph, env, fx_node.kwargs.get("eps", 1e-5))
        return lower_rms_norm(graph, args[0], gamma, eps)
    if name == "layer_norm":
        gamma = resolve(graph, env, fx_node.kwargs["weight"])
        beta = resolve(graph, env, fx_node.kwargs["bias"])
        eps = resolve(graph, env, fx_node.kwargs.get("eps", 1e-5))
        return lower_layer_norm(graph, args[0], gamma, beta, eps)
    if name == "softmax":
        return lower_softmax(graph, args[0], fx_node.kwargs.get("dim", -1))

    raise ValueError("Unrecognized function call")

def emit_unary(graph, op, value):

    return graph.emit(op, [value], value.type)

def emit_binary(graph, op, left, right):

    shape = common_shape(left, right)
    left = stretch(graph, left, shape)
    right = stretch(graph, right, shape)

    return graph.emit(op, [left, right], tensor_type(shape))

def emit_axis(graph, op, value, axis, keepdim):

    if axis is None:
        return graph.emit(op, [value], tensor_type(()), {"axis": None, "keepdim": False})

    index = axis if axis >= 0 else len(value.type.shape) + axis
    shape = list(value.type.shape)

    if keepdim:
        shape[index] = 1
    else:
        del shape[index]

    return graph.emit(op, [value], tensor_type(shape), {"axis": axis, "keepdim": keepdim})

def dimension(env, arg):

    if isinstance(arg, torch.fx.Node):
        size = env[arg]
        if isinstance(size, int):
            return size
        raise ValueError("view size is not a known dimension")

    if isinstance(arg, int):
        return arg

    raise ValueError(f"cannot use {arg!r} as a view size")

def emit_view(graph, value, sizes):

    count = 1
    for dim in value.type.shape:
        count *= dim

    sizes = list(sizes)
    inferred = None
    known = 1

    for index, size in enumerate(sizes):
        if size == -1:
            if inferred is not None:
                raise ValueError("view can infer only one dimension")
            inferred = index
        else:
            known *= size

    if inferred is not None:
        if known == 0 or count % known != 0:
            raise ValueError("view size does not divide the tensor")
        sizes[inferred] = count // known
    elif known != count:
        raise ValueError("view size does not match the tensor")

    shape = tuple(sizes)

    return graph.emit("reshape", [value], tensor_type(shape, value.type.dtype), {"shape": shape})

def emit_transpose(graph, value, dim0, dim1):

    rank = len(value.type.shape)
    first = dim0 if dim0 >= 0 else rank + dim0
    second = dim1 if dim1 >= 0 else rank + dim1
    shape = list(value.type.shape)
    strides = list(value.type.strides)
    shape[first], shape[second] = shape[second], shape[first]
    strides[first], strides[second] = strides[second], strides[first]
    out_type = TensorType(tuple(shape), value.type.dtype, tuple(strides))

    return graph.emit("transpose", [value], out_type, {"dim0": dim0, "dim1": dim1})

def emit_where(graph, condition, yes, no):

    shape = broadcast_shapes(condition.type.shape, yes.type.shape)
    shape = broadcast_shapes(shape, no.type.shape)
    dtype = no.type.dtype if no.type.dtype != "bool" else yes.type.dtype
    condition = stretch(graph, condition, shape)
    yes = stretch(graph, yes, shape)
    no = stretch(graph, no, shape)

    return graph.emit("where", [condition, yes, no], tensor_type(shape, dtype))

def emit_matmul(graph, left, right):

    *batch_left, rows, shared = left.type.shape
    *batch_right, shared_right, cols = right.type.shape

    if shared != shared_right:
        raise ValueError("Shape missmatch")

    batch = broadcast_shapes(batch_left, batch_right)
    shape = batch + (rows, cols)

    return graph.emit("matmul", [left, right], tensor_type(shape))

def stretch(graph, value, shape):

    if value.type.shape == shape:
        return value

    return graph.emit("broadcast", [value], tensor_type(shape, value.type.dtype), {"shape": shape})

def lower_ones_like(graph, value, dtype):

    if dtype == torch.bool:
        one = graph.const(True, "bool")
    else:
        one = graph.const(1.0)

    return stretch(graph, one, value.type.shape)

def lower_gelu(graph, x):

    half = graph.const(0.5)
    one = graph.const(1.0)
    inv_sqrt2 = graph.const(0.7071067811865476)

    scaled = emit_binary(graph, "mul", x, inv_sqrt2)
    curved = graph.emit("erf", [scaled], x.type)
    inner = emit_binary(graph, "add", one, curved)
    half_x = emit_binary(graph, "mul", half, x)

    return emit_binary(graph, "mul", half_x, inner)

def lower_rms_norm(graph, y, gamma, eps):

    if not isinstance(eps, Value):
        eps = graph.const(eps)

    squares = emit_binary(graph, "mul", y, y)
    mean_sq = emit_axis(graph, "mean", squares, -1, True)
    centered = emit_binary(graph, "add", mean_sq, eps)
    inv_rms = graph.emit("rsqrt", [centered], mean_sq.type)
    scaled = emit_binary(graph, "mul", y, inv_rms)

    return emit_binary(graph, "mul", scaled, gamma)

def lower_layer_norm(graph, y, gamma, beta, eps):

    if not isinstance(eps, Value):
        eps = graph.const(eps)

    mean = emit_axis(graph, "mean", y, -1, True)

    centered = emit_binary(graph, "sub", y, mean)
    squared = emit_binary(graph, "mul", centered, centered)
    variance = emit_axis(graph, "mean", squared, -1, True)
    
    std = emit_unary(graph, "sqrt", emit_binary(graph, "add", variance, eps))
    normalized = emit_binary(graph, "div", centered, std)
    scaled = emit_binary(graph, "mul", normalized, gamma)

    return emit_binary(graph, "add", scaled, beta)

def lower_softmax(graph, scores, axis):

    largest = emit_axis(graph, "max", scores, axis, True)
    shifted = emit_binary(graph, "sub", scores, largest)
    exp_scores = emit_unary(graph, "exp", shifted)
    total = emit_axis(graph, "sum", exp_scores, axis, True)

    return emit_binary(graph, "div", exp_scores, total)
    