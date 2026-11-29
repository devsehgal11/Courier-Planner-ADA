import heapq
import random
import time
from dataclasses import dataclass


INF = float("inf")
DEPOT = 0


# phase 1

@dataclass
class Parcel:
    pid: int
    weight: int
    priority: int
    deadline: int
    node: int

    @property
    def score(self):
        return (self.priority * 3) + (24 - self.deadline)


def make_parcels(count, node_count, seed=1):
    generator = random.Random(seed)
    items = []
    for index in range(count):
        items.append(Parcel(
            pid=index + 1,
            weight=generator.randint(1, 10),
            priority=generator.randint(1, 10),
            deadline=generator.randint(2, 24),
            node=generator.randint(1, node_count - 1),
        ))
    return items


def make_graph(node_count, seed=1):
    generator = random.Random(seed)
    roads = {node: [] for node in range(node_count)}
    used_edges = set()
    city_order = list(range(node_count))
    generator.shuffle(city_order)

    def connect(first, second):
        if first == second:
            return
        edge = tuple(sorted((first, second)))
        if edge in used_edges:
            return
        used_edges.add(edge)
        distance = round(generator.uniform(1, 15), 1)
        roads[first].append((second, distance))
        roads[second].append((first, distance))

    for left, right in zip(city_order, city_order[1:]):
        connect(left, right)

    for _ in range(node_count * 2):
        connect(
            generator.randrange(node_count),
            generator.randrange(node_count),
        )
    return roads


# phase 2

def merge_sort(values, key_function):
    if len(values) < 2:
        return list(values)
    middle = len(values) // 2
    first = merge_sort(values[:middle], key_function)
    second = merge_sort(values[middle:], key_function)
    merged = []
    left_index = 0
    right_index = 0

    while left_index < len(first) and right_index < len(second):
        if key_function(first[left_index]) <= key_function(second[right_index]):
            merged.append(first[left_index])
            left_index += 1
        else:
            merged.append(second[right_index])
            right_index += 1

    merged.extend(first[left_index:])
    merged.extend(second[right_index:])
    return merged


def quick_sort(values, key_function):
    if len(values) < 2:
        return list(values)

    pivot = key_function(values[-1])
    before = []
    equal = []
    after = []
    for value in values:
        value_key = key_function(value)
        if value_key < pivot:
            before.append(value)
        elif value_key > pivot:
            after.append(value)
        else:
            equal.append(value)

    return (
        quick_sort(before, key_function)
        + equal
        + quick_sort(after, key_function)
    )


def insertion_sort(values, key_function):
    result = list(values)
    for index in range(1, len(result)):
        current = result[index]
        position = index
        while position > 0:
            if key_function(result[position - 1]) <= key_function(current):
                break
            result[position] = result[position - 1]
            position -= 1
        result[position] = current
    return result


def deadline_key(parcel):
    return parcel.deadline, -parcel.priority


def knapsack(parcels, capacity):
    item_count = len(parcels)
    table = [[0 for _ in range(capacity + 1)] for _ in range(item_count + 1)]

    for row in range(1, item_count + 1):
        parcel = parcels[row - 1]
        for available in range(capacity + 1):
            without_item = table[row - 1][available]
            with_item = 0
            if parcel.weight <= available:
                with_item = table[row - 1][available - parcel.weight] + parcel.score
            table[row][available] = max(without_item, with_item)

    selected = []
    remaining = capacity
    for row in range(item_count, 0, -1):
        parcel = parcels[row - 1]
        if table[row][remaining] != table[row - 1][remaining]:
            selected.append(parcel)
            remaining -= parcel.weight
    selected.reverse()

    return table[item_count][capacity], selected, table


# phase 3

def dijkstra(graph, source):
    distances = {vertex: INF for vertex in graph}
    predecessors = {}
    distances[source] = 0
    queue = [(0, source)]

    while queue:
        current_distance, node = heapq.heappop(queue)
        if current_distance != distances[node]:
            continue

        for neighbour, road_length in graph[node]:
            candidate = current_distance + road_length
            if candidate < distances[neighbour]:
                distances[neighbour] = candidate
                predecessors[neighbour] = node
                heapq.heappush(queue, (candidate, neighbour))

    return distances, predecessors


def build_path(predecessors, source, target):
    path = []
    node = target
    while True:
        path.append(node)
        if node == source:
            break
        node = predecessors[node]
    path.reverse()
    return path


def distance_matrix(graph, nodes):
    all_distances = {}
    all_predecessors = {}
    for node in nodes:
        all_distances[node], all_predecessors[node] = dijkstra(graph, node)
    return all_distances, all_predecessors


def nearest_neighbor(distances, start, stops):
    unvisited = set(stops)
    route = [start]
    current = start
    route_length = 0

    while unvisited:
        next_stop = min(unvisited, key=lambda stop: distances[current][stop])
        route_length += distances[current][next_stop]
        route.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    route_length += distances[current][start]
    route.append(start)
    return route, route_length


def route_length(distances, route):
    return sum(
        distances[first][second]
        for first, second in zip(route, route[1:])
    )


def two_opt(distances, route):
    best_route = list(route)
    changed = True

    while changed:
        changed = False
        for left in range(1, len(best_route) - 2):
            for right in range(left + 1, len(best_route) - 1):
                before = (
                    distances[best_route[left - 1]][best_route[left]]
                    + distances[best_route[right]][best_route[right + 1]]
                )
                after = (
                    distances[best_route[left - 1]][best_route[right]]
                    + distances[best_route[left]][best_route[right + 1]]
                )
                if after + 1e-9 < before:
                    best_route[left:right + 1] = reversed(best_route[left:right + 1])
                    changed = True

    return best_route, route_length(distances, best_route)


def expand_route(predecessors, route):
    complete_path = [route[0]]
    for start, end in zip(route, route[1:]):
        segment = build_path(predecessors[start], start, end)
        complete_path.extend(segment[1:])
    return complete_path


# phase 4

def measure(run, repeat=3):
    fastest = INF
    for _ in range(repeat):
        started = time.perf_counter()
        run()
        elapsed = time.perf_counter() - started
        fastest = min(fastest, elapsed)
    return fastest


def run_benchmarks():
    results = {}

    sort_sizes = [100, 500, 1000, 2000]
    sort_rows = []
    for size in sort_sizes:
        sample = make_parcels(size, 50, seed=size)
        sort_rows.append((
            size,
            measure(lambda: merge_sort(sample, deadline_key)),
            measure(lambda: quick_sort(sample, deadline_key)),
            measure(lambda: insertion_sort(sample, deadline_key)),
        ))
    results["sort"] = sort_rows

    knapsack_sizes = [50, 100, 200, 400]
    knapsack_rows = []
    for size in knapsack_sizes:
        sample = make_parcels(size, 50, seed=size)
        knapsack_rows.append((
            size,
            measure(lambda: knapsack(sample, 100), repeat=2),
        ))
    results["knapsack"] = knapsack_rows

    dijkstra_sizes = [100, 500, 1000, 2000]
    dijkstra_rows = []
    for size in dijkstra_sizes:
        network = make_graph(size, seed=size)
        dijkstra_rows.append((
            size,
            measure(lambda: dijkstra(network, 0)),
        ))
    results["dijkstra"] = dijkstra_rows

    tsp_sizes = [20, 50, 100, 200]
    tsp_rows = []
    for stop_count in tsp_sizes:
        network = make_graph(stop_count + 1, seed=stop_count)
        delivery_nodes = list(range(1, stop_count + 1))
        distances, _ = distance_matrix(network, [0] + delivery_nodes)
        nn_time = measure(
            lambda: nearest_neighbor(distances, 0, delivery_nodes)
        )
        nn_route, nn_distance = nearest_neighbor(
            distances,
            0,
            delivery_nodes,
        )
        opt_time = measure(
            lambda: two_opt(distances, nn_route),
            repeat=1,
        )
        _, opt_distance = two_opt(distances, nn_route)
        tsp_rows.append((
            stop_count,
            nn_time,
            opt_time,
            nn_distance,
            opt_distance,
        ))
    results["tsp"] = tsp_rows
    return results


def print_benchmarks(results):
    print("\nSorting time (seconds), parcels sorted by deadline")
    print(f"{'n':>6} {'merge':>10} {'quick':>10} {'insertion':>10}")
    for size, merge_time, quick_time, insertion_time in results["sort"]:
        print(
            f"{size:>6} "
            f"{merge_time:>10.5f} "
            f"{quick_time:>10.5f} "
            f"{insertion_time:>10.5f}"
        )

    print("\nKnapsack DP time (seconds), capacity = 100 kg")
    print(f"{'n':>6} {'time':>10}")
    for size, elapsed in results["knapsack"]:
        print(f"{size:>6} {elapsed:>10.5f}")

    print("\nDijkstra time (seconds), single source, graph with n nodes")
    print(f"{'n':>6} {'time':>10}")
    for size, elapsed in results["dijkstra"]:
        print(f"{size:>6} {elapsed:>10.5f}")

    print("\nNearest-neighbour TSP vs 2-opt improvement")
    print(
        f"{'stops':>6} {'NN time':>10} {'2opt time':>10} "
        f"{'NN len':>10} {'2opt len':>10} {'gain %':>8}"
    )
    for count, nn_time, opt_time, nn_length, opt_length in results["tsp"]:
        gain = ((nn_length - opt_length) / nn_length) * 100
        print(
            f"{count:>6} "
            f"{nn_time:>10.5f} "
            f"{opt_time:>10.5f} "
            f"{nn_length:>10.1f} "
            f"{opt_length:>10.1f} "
            f"{gain:>8.1f}"
        )


def save_chart(results, filename="runtime_chart.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed, skipping chart (pip install matplotlib)")
        return

    figure, axes = plt.subplots(2, 2, figsize=(10, 7))

    sorting = results["sort"]
    axes[0][0].plot(
        [row[0] for row in sorting],
        [row[1] for row in sorting],
        marker="o",
        label="merge",
    )
    axes[0][0].plot(
        [row[0] for row in sorting],
        [row[2] for row in sorting],
        marker="o",
        label="quick",
    )
    axes[0][0].plot(
        [row[0] for row in sorting],
        [row[3] for row in sorting],
        marker="o",
        label="insertion",
    )
    axes[0][0].set_yscale("log")
    axes[0][0].set_title("Sorting")
    axes[0][0].legend()

    knapsack = results["knapsack"]
    axes[0][1].plot(
        [row[0] for row in knapsack],
        [row[1] for row in knapsack],
        marker="o",
        color="tab:green",
    )
    axes[0][1].set_title("Knapsack DP (capacity 100)")

    dijkstra = results["dijkstra"]
    axes[1][0].plot(
        [row[0] for row in dijkstra],
        [row[1] for row in dijkstra],
        marker="o",
        color="tab:red",
    )
    axes[1][0].set_title("Dijkstra (single source)")

    tsp = results["tsp"]
    axes[1][1].plot(
        [row[0] for row in tsp],
        [row[1] for row in tsp],
        marker="o",
        label="nearest neighbour",
    )
    axes[1][1].plot(
        [row[0] for row in tsp],
        [row[2] for row in tsp],
        marker="o",
        label="2-opt",
    )
    axes[1][1].set_title("TSP route building")
    axes[1][1].legend()

    for axis in axes.flat:
        axis.set_xlabel("input size")
        axis.set_ylabel("seconds")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(filename, dpi=130)
    print(f"\nRuntime chart saved to {filename}")


def demo(num_parcels=25, num_nodes=15, capacity=40, seed=7):
    graph = make_graph(num_nodes, seed)
    parcels = make_parcels(num_parcels, num_nodes, seed)

    print("=" * 60)
    print("PHASE 1: problem setup")
    print("=" * 60)
    print(
        f"Parcels: {num_parcels}, road nodes: {num_nodes} "
        "(node 0 is the depot)"
    )
    print(f"Van capacity: {capacity} kg")
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'due(h)':>6} {'node':>4} {'score':>5}")
    for parcel in parcels:
        print(
            f"{parcel.pid:>3} "
            f"{parcel.weight:>3} "
            f"{parcel.priority:>4} "
            f"{parcel.deadline:>6} "
            f"{parcel.node:>4} "
            f"{parcel.score:>5}"
        )

    print("\n" + "=" * 60)
    print("PHASE 2: prioritisation and box filling")
    print("=" * 60)
    ordered = merge_sort(parcels, deadline_key)
    print("Order after merge sort (deadline, then priority):")
    print(
        "  "
        + ", ".join(
            f"P{parcel.pid}(d={parcel.deadline})"
            for parcel in ordered
        )
    )

    best_score, selected, dp_table = knapsack(ordered, capacity)
    selected_weight = sum(parcel.weight for parcel in selected)
    print(
        f"\nKnapsack result: score {best_score}, "
        f"weight {selected_weight}/{capacity} kg, "
        f"{len(selected)} parcels"
    )
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'due(h)':>6} {'node':>4}")
    for parcel in selected:
        print(
            f"{parcel.pid:>3} "
            f"{parcel.weight:>3} "
            f"{parcel.priority:>4} "
            f"{parcel.deadline:>6} "
            f"{parcel.node:>4}"
        )

    left_for_next_trip = [
        parcel.pid for parcel in ordered if parcel not in selected
    ]
    print(f"Left for the next trip: {left_for_next_trip}")

    print(
        "\nDP table, last row "
        f"(best score for each capacity 0..{capacity}):"
    )
    print("  " + " ".join(str(value) for value in dp_table[len(ordered)]))

    print("\n" + "=" * 60)
    print("PHASE 3: route maker and graph processing")
    print("=" * 60)
    stops = sorted({parcel.node for parcel in selected})
    distances, predecessors = distance_matrix(graph, [DEPOT] + stops)

    print("Shortest distance from depot to each stop (Dijkstra):")
    for stop in stops:
        path = build_path(predecessors[DEPOT], DEPOT, stop)
        print(
            f"  node {stop:>2}: "
            f"{distances[DEPOT][stop]:>5.1f} km via {path}"
        )

    route, route_distance = nearest_neighbor(distances, DEPOT, stops)
    print(f"\nNearest-neighbour stop order: {route}")
    print(f"Route length: {route_distance:.1f} km")
    print(f"Full road path: {expand_route(predecessors, route)}")

    improved_route, improved_distance = two_opt(distances, route)
    print(
        f"\nAfter 2-opt: {improved_route} "
        f"({improved_distance:.1f} km)"
    )

    print("\nDelivery schedule (nearest-neighbour order):")
    elapsed = 0
    current = DEPOT
    for stop in route[1:-1]:
        elapsed += distances[current][stop]
        current = stop
        for parcel in selected:
            if parcel.node == stop:
                status = "ok" if elapsed / 30 <= parcel.deadline else "LATE"
                print(
                    f"  stop node {stop:>2}: "
                    f"parcel P{parcel.pid:<3} "
                    f"km so far {elapsed:>5.1f}  "
                    f"due {parcel.deadline:>2}h  [{status}]"
                )
    print("(travel time assumes an average speed of 30 km/h)")

    print("\n" + "=" * 60)
    print("PHASE 4: performance testing")
    print("=" * 60)
    benchmark_results = run_benchmarks()
    print_benchmarks(benchmark_results)
    save_chart(benchmark_results)


if __name__ == "__main__":
    demo()
