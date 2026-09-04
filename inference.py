"""
inference.py

Multi-hop inference (#36) and property inheritance.

Walks typed relationship chains to produce stated conclusions:

  ISA chain:  apple ISA fruit ISA food  →  "apple is a kind of food"
  Inheritance: dog ISA animal, animal IS alive  →  "dog IS alive"
               (inherited because dog is-a animal and animal is alive)

This deliberately does NOT use the generic links/internal_links that
the Activation Engine walks. Those are loose associations (could mean
anything: property, action, co-occurrence). Typed links (ISA, IS)
are narrow and explicit, so an inference here is only as strong as
what was directly taught.

Read-only against the Brain. Never modifies the graph.
"""


def infer_chain(brain, concept, max_depth=6):
    """
    Walks the ISA chain starting at `concept`.
    Returns a list of names, e.g. ["apple", "fruit", "food"].
    """

    concept = concept.lower().strip()

    if concept not in brain.cells:

        return []

    chain = [concept]
    visited = {concept}
    current = concept

    for _ in range(max_depth):

        cell = brain.cells.get(current)

        if cell is None or not cell.is_a_links:

            break

        next_step = max(cell.is_a_links.items(), key=lambda item: item[1])[0]

        if next_step in visited:

            break

        chain.append(next_step)
        visited.add(next_step)
        current = next_step

    return chain


def inherit(brain, concept, max_depth=6):
    """
    Property inheritance via the ISA chain.

    Collects all IS properties of `concept` and of every ancestor
    in its ISA chain, marking each as either direct or inherited.

    Example:
        dog ISA animal
        animal IS alive
        dog IS loyal

        inherit(brain, "dog") returns:
        {
          "loyal": ("direct", 1),
          "alive": ("inherited via animal", 1),
        }

    Negative links (IS_NOT) are also collected and override any
    positive IS fact — if something is explicitly taught as NOT
    having a property, that wins.

    Returns: dict of property_name -> (source_label, weight)
    """

    concept = concept.lower().strip()

    if concept not in brain.cells:

        return {}

    chain = infer_chain(brain, concept, max_depth=max_depth)

    # collect all positive IS properties
    properties = {}

    for i, name in enumerate(chain):

        cell = brain.cells.get(name)

        if cell is None:

            continue

        source = "direct" if i == 0 else f"inherited via {name}"

        for prop, weight in cell.is_links.items():

            if prop not in properties:  # direct facts take precedence

                properties[prop] = (source, weight)

    # collect IS_NOT overrides — these always win
    is_not = {}

    for name in chain:

        cell = brain.cells.get(name)

        if cell is None:

            continue

        for prop in cell.is_not_links:

            is_not[prop] = name  # where the denial came from

    # remove any positives that were explicitly denied
    for prop in is_not:

        properties.pop(prop, None)

    return properties, is_not


def explain_chain(chain):
    """
    Turns ["apple", "fruit", "food"] into a readable sentence.
    Returns None if chain length < 2.
    """

    if len(chain) < 2:

        return None

    steps = [f"{chain[i]} is a {chain[i+1]}" for i in range(len(chain) - 1)]

    explanation = ". ".join(steps) + ". "

    if len(chain) > 2:

        explanation += f"Therefore: {chain[0]} is a kind of {chain[-1]}."

    else:

        explanation += "(direct relationship, no further chain)"

    return explanation


def explain_inheritance(brain, concept):
    """
    Produces a readable summary of what a concept IS, including
    both direct and inherited properties, and any explicit denials.
    """

    concept = concept.lower().strip()

    if concept not in brain.cells:

        return f"I don't know the word '{concept}' yet."

    result = inherit(brain, concept)
    properties, denials = result

    lines = []

    chain = infer_chain(brain, concept)

    if len(chain) >= 2:

        lines.append(f"{concept} is a kind of {chain[-1]}.")

    direct = [(p, w) for p, (s, w) in properties.items() if s == "direct"]
    inherited = [(p, s, w) for p, (s, w) in properties.items() if s != "direct"]

    if direct:

        props = ", ".join(p for p, _ in direct)
        lines.append(f"{concept} IS: {props}.")

    if inherited:

        for prop, source, _ in inherited:

            lines.append(f"{concept} IS {prop} (inherited — {source}).")

    if denials:

        for prop, via in denials.items():

            lines.append(f"{concept} IS_NOT {prop} (explicitly denied via {via}).")

    if not lines:

        return f"I don't know enough about '{concept}' to describe it yet."

    return " ".join(lines)


def show_inference(brain, concept, max_depth=6):

    print()
    print("=" * 40)
    print(f"INFERENCE: '{concept}'")
    print("=" * 40)

    if concept.lower().strip() not in brain.cells:

        print(f"'{concept}' is not a known concept yet.")
        return

    print(explain_inheritance(brain, concept))

