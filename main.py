import os
import sys


INF = 10**9


def antichain(masks):
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    for mask in masks:
        dominated = False
        for other in kept:
            if mask & other == mask:
                dominated = True
                break
        if not dominated:
            kept.append(mask)
    return kept


def greedy_bounds(remaining, sets, universe_size):
    best = INF
    rem = remaining
    count = 0
    while rem:
        best_mask = 0
        best_gain = 0
        for mask in sets:
            gain = (mask & rem).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = mask
        if not best_mask:
            return INF
        rem &= ~best_mask
        count += 1
    best = count

    degrees = [1] * universe_size
    for mask in sets:
        bits = mask
        while bits:
            bit = bits & -bits
            degrees[bit.bit_length() - 1] += 1
            bits ^= bit
    # One rarity-weighted greedy pass gives a tighter ceiling at low cost.
    weights = [(1 << 16) // degrees[i] for i in range(universe_size)]
    for scale in (5,):
        rem = remaining
        count = 0
        while rem:
            best_mask = 0
            best_score = -1
            for mask in sets:
                gain_mask = mask & rem
                if not gain_mask:
                    continue
                weighted = 0
                bits = gain_mask
                while bits:
                    bit = bits & -bits
                    weighted += weights[bit.bit_length() - 1]
                    bits ^= bit
                score = weighted * scale + gain_mask.bit_count()
                if score > best_score:
                    best_score = score
                    best_mask = mask
            if not best_mask:
                return INF
            rem &= ~best_mask
            count += 1
        if count < best:
            best = count
    return best


def capacity_lower_bound(element_count, sets):
    sizes = sorted((mask.bit_count() for mask in sets), reverse=True)
    total = 0
    for index, size in enumerate(sizes, 1):
        total += size
        if total >= element_count:
            return index
    return INF


def max_clique_size(adjacency, vertex_count):
    best = 0
    order = sorted(range(vertex_count), key=lambda v: adjacency[v].bit_count(), reverse=True)
    candidates = (1 << vertex_count) - 1
    size = 0
    for v in order:
        bit = 1 << v
        if candidates & bit:
            size += 1
            candidates &= adjacency[v]
    best = max(best, size)

    def expand(candidates, size):
        nonlocal best
        if not candidates:
            if size > best:
                best = size
            return
        vertices = []
        colors = []
        uncolored = candidates
        color = 0
        while uncolored:
            color += 1
            available = uncolored
            while available:
                bit = available & -available
                v = bit.bit_length() - 1
                uncolored ^= bit
                available ^= bit
                vertices.append(v)
                colors.append(color)
                available &= ~adjacency[v]
        for i in range(len(vertices) - 1, -1, -1):
            if size + colors[i] <= best:
                return
            v = vertices[i]
            bit = 1 << v
            if candidates & bit:
                candidates ^= bit
                expand(candidates & adjacency[v], size + 1)

    expand((1 << vertex_count) - 1, 0)
    return best


def packing_lower_bound(remaining, coverers):
    vertices = []
    bits = remaining
    while bits:
        bit = bits & -bits
        vertices.append(bit.bit_length() - 1)
        bits ^= bit
    n = len(vertices)
    if n <= 1:
        return n
    support = [coverers[v] for v in vertices]
    if n == 2:
        return 1 if support[0] & support[1] else 2
    adjacency = [0] * n
    for i in range(n):
        si = support[i]
        for j in range(i + 1, n):
            if not (si & support[j]):
                adjacency[i] |= 1 << j
                adjacency[j] |= 1 << i
    return max_clique_size(adjacency, n)


def dual_lower_bound(remaining, sets, universe_size, coverers):
    elements = []
    bits = remaining
    while bits:
        bit = bits & -bits
        elements.append(bit.bit_length() - 1)
        bits ^= bit
    if not elements:
        return 0
    best_sum = 0
    scale = 4096

    def evaluate(order):
        weights = [0] * universe_size
        slack = [scale] * len(sets)
        total = 0
        for e in order:
            residual = scale
            covering = coverers[e]
            while covering:
                bit = covering & -covering
                index = bit.bit_length() - 1
                if slack[index] < residual:
                    residual = slack[index]
                covering ^= bit
            if residual:
                weights[e] = residual
                total += residual
                covering = coverers[e]
                while covering:
                    bit = covering & -covering
                    index = bit.bit_length() - 1
                    slack[index] -= residual
                    covering ^= bit
        return total

    by_support = sorted(elements, key=lambda e: coverers[e].bit_count())
    orders = [
        by_support,
        by_support[::-1],
        elements,
        elements[::-1],
        sorted(elements, key=lambda e: (coverers[e].bit_count(), e)),
        sorted(elements, key=lambda e: (-coverers[e].bit_count(), -e)),
    ]
    for order in orders:
        value = evaluate(order)
        if value > best_sum:
            best_sum = value
    return (best_sum + scale - 1) // scale


def solve_component(remaining, sets, universe_size):
    fixed = 0
    reduced = False
    while remaining:
        residual = [mask & remaining for mask in sets if mask & remaining]
        residual = antichain(residual)
        reached = 0
        seen_once = 0
        seen_twice = 0
        for mask in residual:
            reached |= mask
            seen_twice |= seen_once & mask
            seen_once |= mask
        if reached != remaining:
            return INF
        unique = seen_once & ~seen_twice
        sets = residual
        if unique:
            forced = [mask for mask in residual if mask & unique]
            union = 0
            for mask in forced:
                union |= mask
            remaining &= ~union
            fixed += len(forced)
            reduced = True
            continue

        # Remove an easier element when every subset covering a harder element
        # also covers it. Covering the harder element then implies the easier
        # one for free.
        covers = []
        bits = remaining
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            family = 0
            for i, mask in enumerate(sets):
                if mask & bit:
                    family |= 1 << i
            covers.append((e, family))
            bits ^= bit
        kept_elements = []
        for i, (e, family) in enumerate(covers):
            dominated = False
            for j, (_, other) in enumerate(covers):
                if i != j and other & ~family == 0:
                    if family != other or i > j:
                        dominated = True
                        break
            if not dominated:
                kept_elements.append(e)
        new_mask = 0
        for e in kept_elements:
            new_mask |= 1 << e
        if new_mask != remaining:
            remaining = new_mask
            sets = antichain([mask & remaining for mask in sets if mask & remaining])
            reduced = True
            continue
        break

    if not remaining:
        return fixed
    if reduced:
        components = split_components(remaining, sets)
        if len(components) > 1:
            answer = fixed
            for component_mask, component_sets in components:
                value = solve_component(
                    component_mask, component_sets, universe_size
                )
                if value >= INF:
                    return INF
                answer += value
            return answer

    # Build the element-to-subset incidence bitsets.
    coverers = [0] * universe_size
    for i, mask in enumerate(sets):
        index_bit = 1 << i
        bits = mask
        while bits:
            bit = bits & -bits
            coverers[bit.bit_length() - 1] |= index_bit
            bits ^= bit
    for e in range(universe_size):
        if remaining >> e & 1 and coverers[e] == 0:
            return INF

    element_count = remaining.bit_count()
    lower = capacity_lower_bound(element_count, sets)
    packing = packing_lower_bound(remaining, coverers)
    if packing > lower:
        lower = packing
    dual = dual_lower_bound(remaining, sets, universe_size, coverers)
    if dual > lower:
        lower = dual
    upper = greedy_bounds(remaining, sets, universe_size)
    if lower >= upper:
        return fixed + upper

    sorted_sizes = sorted((mask.bit_count() for mask in sets), reverse=True)
    capacity_sum = [0]
    for size in sorted_sizes:
        capacity_sum.append(capacity_sum[-1] + size)

    cover_lists = [[] for _ in range(universe_size)]
    for mask in sets:
        bits = mask
        while bits:
            bit = bits & -bits
            cover_lists[bit.bit_length() - 1].append(mask)
            bits ^= bit
    for values in cover_lists:
        values.sort(key=int.bit_count, reverse=True)

    element_order = []
    bits = remaining
    while bits:
        bit = bits & -bits
        element_order.append(bit.bit_length() - 1)
        bits ^= bit
    size_of = {mask: mask.bit_count() for mask in sets}
    element_order.sort(
        key=lambda e: (
            coverers[e].bit_count(),
            sum(size_of[mask] for mask in cover_lists[e]),
            e,
        )
    )
    element_bits = [1 << e for e in range(universe_size)]

    failed = {}

    def can_cover(rem, limit):
        if not rem:
            return True
        if limit <= 0:
            return False
        previous = failed.get(rem)
        if previous is not None and previous >= limit:
            return False
        count = rem.bit_count()
        if count > capacity_sum[limit]:
            failed[rem] = limit
            return False

        pivot = element_order[0]
        for e in element_order:
            if rem & element_bits[e]:
                pivot = e
                break

        if limit == 1:
            for mask in cover_lists[pivot]:
                if mask & rem == rem:
                    return True
            failed[rem] = limit
            return False

        candidates = [mask & rem for mask in cover_lists[pivot]]
        if rem in candidates:
            return True
        candidates.sort(key=int.bit_count, reverse=True)
        kept = []
        for part in candidates:
            dominated = False
            for other in kept:
                if part & other == part:
                    dominated = True
                    break
            if not dominated:
                kept.append(part)

        minimum_gain = count - capacity_sum[limit - 1]
        for part in kept:
            gain = part.bit_count()
            if gain < minimum_gain:
                break
            if limit == 2:
                need = rem & ~part
                second_pivot = element_order[0]
                for e in element_order:
                    if need & element_bits[e]:
                        second_pivot = e
                        break
                for mask in cover_lists[second_pivot]:
                    if mask & need == need:
                        return True
                continue
            if can_cover(rem & ~part, limit - 1):
                return True
        failed[rem] = limit
        return False

    target = lower
    while target < upper:
        if can_cover(remaining, target):
            return fixed + target
        target += 1
    return fixed + upper


def split_components(remaining, sets):
    elements = []
    bits = remaining
    while bits:
        bit = bits & -bits
        elements.append(bit.bit_length() - 1)
        bits ^= bit
    parent = {e: e for e in elements}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for mask in sets:
        first = None
        bits = mask & remaining
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            if first is None:
                first = e
            else:
                union(first, e)
            bits ^= bit
    groups = {}
    for e in elements:
        groups.setdefault(find(e), []).append(e)
    components = []
    for group in groups.values():
        comp_mask = 0
        for e in group:
            comp_mask |= 1 << e
        comp_sets = []
        for mask in sets:
            part = mask & comp_mask
            if part:
                comp_sets.append(part)
        components.append((comp_mask, antichain(list(set(comp_sets)))))
    return components


def solve_instance(universe_size, raw_masks):
    full = (1 << universe_size) - 1
    union = 0
    for mask in raw_masks:
        union |= mask
    if union != full:
        return -1

    remaining = full
    sets = antichain([mask for mask in set(raw_masks) if mask])
    fixed = 0
    while remaining:
        residual = antichain([mask & remaining for mask in sets if mask & remaining])
        reached = 0
        seen_once = 0
        seen_twice = 0
        for mask in residual:
            reached |= mask
            seen_twice |= seen_once & mask
            seen_once |= mask
        if reached != remaining:
            return -1
        unique = seen_once & ~seen_twice
        if not unique:
            sets = residual
            break
        forced = [mask for mask in residual if mask & unique]
        covered = 0
        for mask in forced:
            covered |= mask
        remaining &= ~covered
        fixed += len(forced)
        sets = residual
    if not remaining:
        return fixed

    components = split_components(remaining, sets)
    answer = fixed
    for comp_mask, comp_sets in components:
        value = solve_component(comp_mask, comp_sets, universe_size)
        if value >= INF:
            return -1
        answer += value
    return answer


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [name for name in os.listdir(input_dir) if name.endswith(".in")]
    name = names[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        data = list(map(int, handle.read().split()))
    pos = 0
    tests = data[pos]
    pos += 1
    answers = []
    for _ in range(tests):
        universe_size = data[pos]
        subset_count = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(subset_count):
            size = data[pos]
            pos += 1
            mask = 0
            for element in data[pos : pos + size]:
                mask |= 1 << element
            pos += size
            masks.append(mask)
        answers.append(solve_instance(universe_size, masks))
    output = ("\n".join(map(str, answers)) + "\n").encode("ascii")
    output_name = name[:-3] + ".out"
    with open(os.path.join(output_dir, output_name), "wb") as handle:
        handle.write(output)


if __name__ == "__main__":
    main()
