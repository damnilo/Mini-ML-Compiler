from mlc.passes.elementwise_fusion import elementwise_ops, fuse_elementwise


def fuse_row(graph):

    groups = fuse_elementwise(graph)
    users = {node.output.name: [] for node in graph.nodes}

    for node in graph.nodes:
        for value in node.inputs:
            if value.name in users:
                users[value.name].append(node)

    def names(indexes):
        return {node.output.name for index in indexes for node in groups[index]}

    def makes_cycle(indexes):
        inside_names = names(indexes)
        outside_inputs = set()
        for index in indexes:
            for node in groups[index]:
                for value in node.inputs:
                    if value.name not in inside_names:
                        outside_inputs.add(value.name)

        def reaches(node, seen):
            if node.output.name in seen:
                return False
    
            seen.add(node.output.name)
    
            if node.output.name in outside_inputs:
                return True
    
            for user in users[node.output.name]:
                if user.output.name not in inside_names and reaches(user, seen):
                    return True
    
            return False

        for name in inside_names:
            for user in users[name]:
                if user.output.name not in inside_names and reaches(user, set()):
                    return True
    
        return False

    def touches(index, chosen):
        candidate_names = {node.output.name for node in groups[index]}
        chosen_names = names(chosen)
    
        for node in groups[index]:
            if any(value.name in chosen_names for value in node.inputs):
                return True
    
        for chosen_index in chosen:
            for node in groups[chosen_index]:
                if any(value.name in candidate_names for value in node.inputs):
                    return True
    
        return False

    def grow(seed):
        row_shape = groups[seed][0].inputs[0].type.shape
        chosen = {seed}
        changed = True
    
        while changed:
            changed = False
            for index, group in enumerate(groups):
                if not group or index in chosen:
                    continue
                if not _compatible(group, row_shape):
                    continue
                if not touches(index, chosen):
                    continue
                if makes_cycle(chosen | {index}):
                    continue
                chosen.add(index)
                changed = True
    
        return chosen

    seen = set()
    
    for index, group in enumerate(groups):
        if not group or index in seen or not _is_last_axis_reduction(group):
            continue
    
        chosen = grow(index)
        seen.update(chosen)
        if len(chosen) < 2:
            continue
    
        for other in chosen:
            if other == index:
                continue
    
            groups[index].extend(groups[other])
            groups[other] = []

    order = {node.output.name: position for position, node in enumerate(graph.nodes)}
    result = []
    
    for group in groups:
        if not group:
            continue
    
        group.sort(key=lambda node: order[node.output.name])
        result.append(group)
    
    return result


def _is_last_axis_reduction(group):

    if len(group) != 1 or group[0].op not in ("mean", "sum", "max"):
        return False
    
    node = group[0]
    axis = node.attrs.get("axis")
    
    if axis is None or not node.inputs:
        return False
    
    rank = len(node.inputs[0].type.shape)
    last = axis if axis >= 0 else rank + axis
    
    return last == rank - 1


def _compatible(group, row_shape):

    if _is_last_axis_reduction(group):
        return group[0].inputs[0].type.shape == row_shape
    if any(node.op not in elementwise_ops for node in group):
        return False
    
    return _row_shape_kind(group[0].output.type.shape, row_shape) is not None


def _row_shape_kind(shape, row_shape):

    if shape == row_shape:
        return "full"

    reduced = row_shape[:-1]
    if shape == reduced or shape == reduced + (1,):
        return "reduced"

    return None
