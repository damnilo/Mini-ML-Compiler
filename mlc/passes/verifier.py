def verify(graph):

    defined = set()

    for i in graph.inputs:

        if i.name in defined:
            raise ValueError("Name is already in defined")

        defined.add(i.name)

    for node in graph.nodes:

        for value in node.inputs:

            if value.name not in defined:
                raise ValueError("Value is used before being defined")

        if node.output.name in defined:
            raise ValueError("Name defined twice")

        check_shape(node)
        defined.add(node.output.name)

    if not graph.outputs:
        raise ValueError("Outputs is empty")

    for output in graph.outputs:

        if output.name not in defined:
            raise ValueError("Output not defined")


def check_shape(node):

    op = node.op
    inputs = node.inputs
    out = node.output.type.shape
    dtype = node.output.type.dtype

    if op in ("sqrt", "exp", "erf", "rsqrt", "tril", "contiguous"):
        _expect_count(op, inputs, 1)
        _expect_same(op, inputs[0], out, dtype)
        return

    if op in ("add", "sub", "mul", "div", "pow"):
        _expect_count(op, inputs, 2)
        _expect_same(op, inputs[0], out, dtype)
        _expect_same(op, inputs[1], out, dtype)
        return

    if op == "const":
        _expect_count(op, inputs, 0)
        if out != ():
            raise ValueError("const output shape must be scalar")
        return

    if op == "broadcast":
        _expect_count(op, inputs, 1)
        if out != node.attrs["shape"]:
            raise ValueError("broadcast output shape does not match attrs")
        if inputs[0].type.dtype != dtype:
            raise ValueError("broadcast dtype does not match")
        return

    if op == "transpose":
        _expect_count(op, inputs, 1)
        expected = _transposed_shape(inputs[0].type.shape, node.attrs["dim0"], node.attrs["dim1"])
        if out != expected:
            raise ValueError("transpose output shape does not match")
        if inputs[0].type.dtype != dtype:
            raise ValueError("transpose dtype does not match")
        return

    if op == "reshape":
        _expect_count(op, inputs, 1)
        if out != tuple(node.attrs["shape"]):
            raise ValueError("reshape output shape does not match attrs")
        if _numel(inputs[0].type.shape) != _numel(out):
            raise ValueError("reshape element count does not match")
        if inputs[0].type.dtype != dtype:
            raise ValueError("reshape dtype does not match")
        return

    if op in ("mean", "sum", "max"):
        _expect_count(op, inputs, 1)
        expected = _reduced_shape(inputs[0].type.shape, node.attrs["axis"], node.attrs["keepdim"])
        if out != expected:
            raise ValueError(f"{op} output shape does not match")
        if inputs[0].type.dtype != dtype:
            raise ValueError(f"{op} dtype does not match")
        return

    if op == "where":
        _expect_count(op, inputs, 3)
        for value in inputs:
            if value.type.shape != out:
                raise ValueError("where input shape does not match output")
        if inputs[0].type.dtype != "bool":
            raise ValueError("where condition must be bool")
        value_dtype = inputs[2].type.dtype if inputs[2].type.dtype != "bool" else inputs[1].type.dtype
        if dtype != value_dtype:
            raise ValueError("where output dtype does not match")
        return

    if op == "matmul":
        _expect_count(op, inputs, 2)
        expected = _matmul_shape(inputs[0].type.shape, inputs[1].type.shape)
        if out != expected:
            raise ValueError("matmul output shape does not match")
        return

    raise ValueError(f"unknown op {op}")


def _expect_count(op, inputs, count):

    if len(inputs) != count:
        raise ValueError(f"{op} expects {count} inputs")


def _expect_same(op, value, shape, dtype):

    if value.type.shape != shape or value.type.dtype != dtype:
        raise ValueError(f"{op} input type does not match output")


def _numel(shape):

    count = 1
    for dim in shape:
        count *= dim
    return count


def _axis_index(shape, axis):

    rank = len(shape)
    index = axis if axis >= 0 else rank + axis
    if index < 0 or index >= rank:
        raise ValueError("axis is out of range")
    return index


def _transposed_shape(shape, dim0, dim1):

    first = _axis_index(shape, dim0)
    second = _axis_index(shape, dim1)
    swapped = list(shape)
    swapped[first], swapped[second] = swapped[second], swapped[first]
    return tuple(swapped)


def _reduced_shape(shape, axis, keepdim):

    if axis is None:
        return ()

    index = _axis_index(shape, axis)
    reduced = list(shape)
    if keepdim:
        reduced[index] = 1
    else:
        del reduced[index]
    return tuple(reduced)


def _broadcast_shapes(left, right):

    left = list(left)
    right = list(right)

    while len(left) < len(right):
        left.insert(0, 1)
    while len(right) < len(left):
        right.insert(0, 1)

    out = []
    for i, j in zip(left, right):
        if i == j or i == 1 or j == 1:
            out.append(max(i, j))
        else:
            raise ValueError("shapes do not broadcast")
    return tuple(out)


def _matmul_shape(left, right):

    if len(left) < 2 or len(right) < 2:
        raise ValueError("matmul inputs must have rank at least 2")

    *batch_left, rows, shared = left
    *batch_right, shared_right, cols = right

    if shared != shared_right:
        raise ValueError("matmul inner dimensions do not match")

    return _broadcast_shapes(batch_left, batch_right) + (rows, cols)
