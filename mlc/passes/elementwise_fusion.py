elementwise_ops = (
    "add", "sub", "mul",
    "div", "pow", "sqrt",
    "exp", "erf", "rsqrt",
    "tril", "where",
    "contiguous", "broadcast",
)


def fuse_elementwise(graph):

    groups = []
    group_of = {}
    producer_of = {}

    for node in graph.nodes:
        group_of[node.output.name] = len(groups)
        groups.append([node])
        producer_of[node.output.name] = node

    users = {node.output.name: [] for node in graph.nodes}
    
    for node in graph.nodes:
        for value in node.inputs:
            if value.name in users:
                users[value.name].append(node)

    def merge(producer, consumer):
        source = group_of[producer.output.name]
        target = group_of[consumer.output.name]

        if source == target:
            return

        for member in groups[source]:
            group_of[member.output.name] = target
        
        groups[target].extend(groups[source])
        groups[source] = []

    def makes_cycle(producer, consumer):
    
        inside = {group_of[producer.output.name], group_of[consumer.output.name]}
        inside_names = {member.output.name for index in inside for member in groups[index]}
        outside_inputs = set()

        for index in inside:
            for member in groups[index]:
                for value in member.inputs:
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

    for node in graph.nodes:
        if node.op not in elementwise_ops:
            continue

        for value in node.inputs:
            producer = producer_of.get(value.name)
            if producer is None or producer.op not in elementwise_ops:
                continue
            if producer.output.type.shape != node.output.type.shape:
                continue
            if makes_cycle(producer, node):
                continue
            merge(producer, node)

    order = {node.output.name: index for index, node in enumerate(graph.nodes)}
    result = []
    
    for group in groups:
        if not group:
            continue
        group.sort(key=lambda member: order[member.output.name])
        result.append(group)
    
    return result
