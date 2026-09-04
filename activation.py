"""
activation.py

The Activation Engine (#21-28).

This is the first piece of the brain that DOES something with the
graph instead of just storing it. Give it a starting concept and it
spreads "energy" outward through links, fading as it goes, so you
can see what the brain associates with a thought.

Everything here is READ-ONLY against the permanent Brain (#28) —
it never writes to a Cell's links, importance, or activation count.
The result of a spread lives in a WorkingGraph, which exists only
in RAM for the duration of one thought and is then discarded (#26,
#27). Nothing here ever touches memory/ on disk.
"""


class WorkingGraph:
    """
    The temporary result of one activation spread (#26).
    Exists only in RAM, only for the life of one "thought".

    Maps: concept name -> {
        "energy": float,   how strongly it's currently activated
        "depth":  int,     how many hops from the seed it took to get here
        "parent": str,     which node led here (None for the seed) —
                            used to reconstruct a path, e.g. by
                            common_sense.py. Not used by spread()'s
                            normal ranked() consumers.
    }
    """

    def __init__(self, seed):

        self.seed = seed
        self.nodes = {}

    def add_or_strengthen(self, name, energy, depth, parent=None):
        """
        If a concept is reached by more than one path, keep whichever
        result is stronger (closer / higher energy), since that's the
        more relevant association. The parent of the strongest path
        is recorded alongside it.
        """

        existing = self.nodes.get(name)

        if existing is None or energy > existing["energy"]:

            self.nodes[name] = {"energy": energy, "depth": depth, "parent": parent}

    def path_to(self, name):
        """
        Reconstructs the chain of nodes from the seed to `name`,
        following recorded parents backward then reversing. Returns
        [] if `name` was never reached.
        """

        if name not in self.nodes:

            return []

        chain = [name]
        current = name

        while True:

            parent = self.nodes[current]["parent"]

            if parent is None:

                break

            chain.append(parent)
            current = parent

        chain.reverse()

        return chain

    def ranked(self):
        """
        Returns (name, energy, depth) tuples, strongest first.
        Excludes the seed itself — you already know what you asked.
        """

        items = [
            (name, data["energy"], data["depth"])
            for name, data in self.nodes.items()
            if name != self.seed
        ]

        return sorted(items, key=lambda item: item[1], reverse=True)

    def clear(self):
        """
        Explicit working-memory clear (#27). Calling this is optional
        in Python (garbage collection handles it), but it exists to
        make the "working memory clears after the thought" step
        visible and intentional, matching the architecture.
        """

        self.nodes.clear()


def spread(
    brain,
    seed,
    decay_rate=0.8,
    threshold=0.05,
    max_depth=6,
):
    """
    Spreads activation outward from `seed` through the brain's graph.

    decay_rate : how much energy survives each hop (#22).
                 1.0 -> 0.8 -> 0.64 -> 0.51 -> ... by default.
    threshold  : once a branch's energy drops below this, stop
                 spreading further down that branch (#25).
    max_depth  : hard safety cap on hops, in case threshold alone
                 isn't reached quickly in a very densely connected
                 graph.

    Uses a visited set (#24) so cycles in the graph (which exist —
    e.g. apple <-> fruit after consolidation) can't cause infinite
    loops or repeated re-processing.

    Returns a WorkingGraph (#26) — temporary, RAM-only, never saved.
    """

    seed = seed.lower().strip()

    graph = WorkingGraph(seed)

    if seed not in brain.cells:

        # unknown concept — nothing to spread from. Return an empty
        # working graph rather than crashing; the brain simply
        # doesn't know this word yet.
        return graph

    graph.add_or_strengthen(seed, 1.0, 0)

    visited = set()  # (#24) — node names fully expanded already

    # frontier: list of (name, energy, depth) still to expand
    frontier = [(seed, 1.0, 0)]

    while frontier:

        name, energy, depth = frontier.pop(0)

        if name in visited:

            continue

        visited.add(name)

        if depth >= max_depth:

            continue

        cell = brain.cells.get(name)

        if cell is None:

            continue

        neighbors = cell.all_links()  # external + internal, merged

        if not neighbors:

            continue

        # dampen by branching factor: a hub with 50 connections
        # shouldn't spread as strongly per-neighbor as a concept
        # with 2 connections, or every spread would light up the
        # entire graph through hub words like "noun" or "verb".
        branch_count = len(neighbors)
        branch_dampening = min(1.0, 4.0 / branch_count)

        for neighbor_name, link_weight in neighbors.items():

            if neighbor_name in visited:

                continue

            # stronger taught/discovered links pass more energy,
            # but capped so one huge weight can't bypass decay
            weight_factor = min(1.5, 1.0 + (link_weight / 20))

            next_energy = energy * decay_rate * branch_dampening * weight_factor

            if next_energy < threshold:

                continue

            graph.add_or_strengthen(neighbor_name, next_energy, depth + 1, parent=name)

            frontier.append((neighbor_name, next_energy, depth + 1))

    return graph


def show_spread(brain, seed, decay_rate=0.8, threshold=0.05, max_depth=6, top_n=15):
    """
    Convenience function: spreads activation from `seed` and prints
    a readable report. Does not return anything used for further
    computation — this is for humans to read.
    """

    print()
    print("=" * 40)
    print(f"ACTIVATION SPREAD FROM: '{seed}'")
    print("=" * 40)

    graph = spread(
        brain,
        seed,
        decay_rate=decay_rate,
        threshold=threshold,
        max_depth=max_depth,
    )

    if seed not in brain.cells:

        print(f"'{seed}' is not a known concept yet.")
        graph.clear()
        return

    ranked = graph.ranked()

    if not ranked:

        print(f"'{seed}' has no connections to spread through.")
        graph.clear()
        return

    for name, energy, depth in ranked[:top_n]:

        bar = "#" * max(1, round(energy * 20))

        print(f"  depth {depth}  energy {energy:.3f}  {bar:<20} {name}")

    print()
    print(f"({len(ranked)} concept(s) activated total, showing top {min(top_n, len(ranked))})")

    # working memory clears after the thought is done (#27)
    graph.clear()
