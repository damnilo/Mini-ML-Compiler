from dataclasses import replace

from mlc.ir.graph import tensor_type
from mlc.passes.verifier import verify


def dce(graph):

    live = {value.name for value in graph.outputs}

    for node in reversed(graph.nodes):

        if node.output.name not in live:
            continue

        for value in node.inputs:
            live.add(value.name)

    graph.nodes = [node for node in graph.nodes if node.output.name in live]
    verify(graph)

    return graph

def cse(graph):

    seen = {}
    redirect = {}
    kept = []

    for node in graph.nodes:

        inputs = tuple(redirect.get(value.name, value) for value in node.inputs)
        key = (
            node.op,
            tuple(value.name for value in inputs),
            tuple(sorted(node.attrs.items())),
            node.output.type.dtype,
            node.output.type.shape,
        )

        if key in seen:
            redirect[node.output.name] = seen[key]
            continue

        if inputs != node.inputs:
            node = replace(node, inputs=inputs)

        seen[key] = node.output
        kept.append(node)

    graph.nodes = kept
    graph.outputs = [redirect.get(value.name, value) for value in graph.outputs]
    verify(graph)
    return graph

def fold(graph):

    producers = {}
    redirect = {}
    kept = []

    def literal(value):
        value = redirect.get(value.name, value)
        node = producers.get(value.name)
        if node is None:
            return None
        if node.op == "const":
            number = node.attrs["value"]
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                return None
            return number
        if node.op == "broadcast":
            return literal(node.inputs[0])
        return None

    def materialize(number, shape, dtype):
        value = graph.const(number, dtype)
        const_node = graph.nodes[-1]
        producers[const_node.output.name] = const_node
        kept.append(const_node)

        if shape == ():
            return const_node.output

        graph.emit("broadcast", [value], tensor_type(shape, dtype), {"shape": tuple(shape)})
        broadcast_node = graph.nodes[-1]
        producers[broadcast_node.output.name] = broadcast_node
        kept.append(broadcast_node)

        return broadcast_node.output

    for node in list(graph.nodes):
        
        inputs = tuple(redirect.get(value.name, value) for value in node.inputs)
        
        if inputs != node.inputs:
            node = replace(node, inputs=inputs)

        folded = _fold_node(node, literal, materialize)
        
        if folded is not None:
            redirect[node.output.name] = folded
            continue

        producers[node.output.name] = node
        kept.append(node)

    graph.nodes = kept
    graph.outputs = [redirect.get(value.name, value) for value in graph.outputs]
    verify(graph)
    
    return graph

def _fold_node(node, literal, materialize):

    if node.op not in ("add", "sub", "mul", "div") or len(node.inputs) != 2:
        return None
    if node.output.type.dtype != "float32":
        return None

    left, right = node.inputs
    a = literal(left)
    b = literal(right)
    shape = node.output.type.shape
    dtype = node.output.type.dtype

    if a is not None and b is not None:
        if node.op == "div" and b == 0:
            return None
        return materialize(_apply(node.op, a, b), shape, dtype)

    if node.op == "add" and a == 0:
        return right
    if node.op == "add" and b == 0:
        return left
    if node.op == "sub" and b == 0:
        return left
    if node.op == "mul" and (a == 1 or b == 1):
        return right if a == 1 else left
    if node.op == "mul" and (a == 0 or b == 0):
        return materialize(0, shape, dtype)
    if node.op == "div" and b == 1:
        return left
        
    return None

def _apply(op, left, right):

    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    if op == "div":
        return left / right

    raise ValueError(f"cannot fold {op}")