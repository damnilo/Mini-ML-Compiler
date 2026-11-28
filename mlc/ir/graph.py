from dataclasses import dataclass


@dataclass(frozen=True)
class TensorType:
    shape: tuple
    dtype: str
    strides: tuple

    
@dataclass(frozen=True)
class Value:
    name: str
    type: TensorType


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple
    attrs: dict
    output: Value


def contiguous_strides(shape):
    
    stride = 1
    out = [0] * len(shape)
    
    for i in range(len(shape) - 1, -1, -1):
        out[i] = stride
        stride *= shape[i]
    
    return tuple(out)


def tensor_type(shape, dtype="float32"):
    
    shape = tuple(shape)
    
    return TensorType(shape, dtype, contiguous_strides(shape))


def format_type(value_type):
    
    short = "f32" if value_type.dtype == "float32" else value_type.dtype
    dims = ", ".join(str(dim) for dim in value_type.shape)
    
    return f"{short}[{dims}]"


class Graph:

    def __init__(self):
        self.inputs = []
        self.nodes = []
        self.outputs = []
        self._next = 0
        self._defined = set()

    def add_input(self, value_type, name):
    
        if name in self._defined:
            raise ValueError(f"name {name} is already defined")
    
        value = Value(name, value_type)
        self.inputs.append(value)
        self._defined.add(name)
    
        return value

    def const(self, number, dtype="float32"):
    
        return self.emit(
            "const",
            (),
            tensor_type((), dtype),
            {"value": number},
        )

    def emit(self, op, inputs, output_type, attrs=None):
    
        for value in inputs:
            if value.name not in self._defined:
                raise ValueError(f"name {value.name} is used before it is defined")
    
        output = Value(f"v{self._next}", output_type)
    
        self._next += 1
    
        node = Node(op, tuple(inputs), attrs or {}, output)
    
        self.nodes.append(node)
        self._defined.add(output.name)
    
        return output

    def set_output(self, value):
    
        if value.name not in self._defined:
            raise ValueError(f"name {value.name} is not defined")
    
        self.outputs = [value]

    def dump(self):
    
        lines = [f"{value.name} = input : {format_type(value.type)}" for value in self.inputs]
    
        for node in self.nodes:
            names = ", ".join(value.name for value in node.inputs)
            extra = ""
    
            if node.op == "const":
                extra = " " + str(node.attrs["value"])
    
            elif "axis" in node.attrs:
                extra = " axis=" + str(node.attrs["axis"])
    
            lines.append(
                f"{node.output.name} = {node.op}{extra}({names}) -> {format_type(node.output.type)}"
            )
    
        returned = ", ".join(value.name for value in self.outputs)
        lines.append("return " + returned)
    
        return "\n".join(lines)