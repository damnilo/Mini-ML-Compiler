
import torch
from mlc.ir.graph import Graph


def interpret(graph, inputs):

    env = {}

    for value in graph.inputs:
        env[value.name] = inputs[value.name]

    for node in graph.nodes:
        args = [env[value.name] for value in node.inputs]
        env[node.output.name] = run(node.op, args, node.attrs, node.output.type.dtype)

    if not graph.outputs:
        raise ValueError("Graph does not have an exit")

    return env[graph.outputs[0].name]

def run(op, args, attrs, dtype):

    if op == "const":
        return torch.tensor(attrs["value"], dtype=torch_dtype(dtype))
        
    if op == "add":
        return args[0] + args[1]
    if op == "sub":
        return args[0] - args[1]
    if op == "mul":
        return args[0] * args[1]
    if op == "div":
        return args[0] / args[1]
    if op == "neg":
        return -args[0]
    
    if op == "exp":
        return torch.exp(args[0])
    if op == "tanh":
        return torch.tanh(args[0])
    if op == "erf":
        return torch.erf(args[0])
    if op == "sqrt":
        return torch.sqrt(args[0])
    if op == "rsqrt":
        return torch.rsqrt(args[0])
    if op == "pow":
        return torch.pow(args[0], args[1])
    
    if op == "sum":
        return args[0].sum(dim=attrs["axis"], keepdim=attrs["keepdim"])
    if op == "mean":
        return args[0].mean(dim=attrs["axis"], keepdim=attrs["keepdim"])
    if op == "max" and "axis" in attrs:
        return args[0].amax(dim=attrs["axis"], keepdim=attrs["keepdim"])
    if op == "max":
        return torch.maximum(args[0], args[1])
    
    if op == "where":
        return torch.where(args[0], args[1], args[2])
    if op == "cast":
        return args[0].to(dtype=torch_dtype(attrs["dtype"]))

    if op == "matmul":
        return args[0] @ args[1]
    if op == "broadcast":
        return args[0].expand(attrs["shape"])
    if op == "ones_like":
        return torch.ones_like(args[0])
    if op == "transpose":
        return args[0].transpose(attrs["dim0"], attrs["dim1"])
    if op == "reshape":
        return args[0].reshape(attrs["shape"])
    if op == "tril":
        return torch.tril(args[0])
    if op == "mask_fill":
        return args[0].masked_fill(attrs["condition"], attrs["value"])
    if op == "contiguous":
        return args[0].contiguous()
    if op == "view":
        return args[0].reshape(attrs["shape"])

    raise ValueError("Unrecognized operation")

def torch_dtype(dtype):

    if dtype == "float32":
        return torch.float32
    if dtype == "bool":
        return torch.bool
    
    raise ValueError("Unrecognized data type")