"""
common_sense.py

Common Sense (#39) — "why does X relate to Y" reasoning, built on
top of the Activation Engine's existing spread/decay/path data.

IMPORTANT — WHAT THIS IS AND ISN'T:

This is deliberately the CHEAPER of two possible designs. It reuses
activation spreading (generic, untyped links) rather than building a
new explicit "causes" or "enables" relationship type. That tradeoff
was made on purpose, with eyes open, after the same mistake that hit
the is-a feature: guessing relationships from co-occurrence can
produce confident-sounding nonsense (the earlier "park is a dog"
failure).

So this engine NEVER claims something IS TRUE. It only ever reports
that two concepts are ASSOCIATED in the graph, with a strength and a
path, and the language used to describe that association is always
hedged according to how strong the path actually is. This file's
entire job is to make sure that hedge never gets dropped — if
anything here starts sounding more confident than "these concepts
are associated," that's a bug, not a feature.

This is structurally different from inference.py's is-a chains,
which ARE dependable (they're built from explicitly taught facts).
Output from this file should never be visually or verbally
indistinguishable from an is-a inference — the two must not be
confused for each other by a reader.

KNOWN LIMITATION: this engine only walks Cell.links/internal_links
(the same data activation.py spreads through). It does NOT see
Experiences (#32) — if "X" relates to "Y" only through a recorded
event (e.g. "tired :: sleep" stored as an Experience rather than a
property link), this engine will report no connection found, even
though the brain does know about it. This was discovered directly
while testing: a 2-word line like "tired sleep" gets routed to
Experience storage instead of a property link whenever its second
word is already a known verb — and once that happens, it's invisible
here. Fixing this would mean teaching this engine to also traverse
ExperienceStore, which hasn't been done — flagged as a real gap
rather than silently worked around.
"""

from activation import spread


# weight names by raw energy at the END of a path — only the final
# hop's energy is checked, since that's roughly representative of
# how much the chain has decayed overall, and is the figure the
# person would intuitively want to know about ("how confident
# should I be in this connection by the time we got there").
def _confidence_label(end_energy):

    if end_energy >= 0.35:

        return "closely associated with"

    if end_energy >= 0.15:

        return "loosely associated with"

    return "very weakly, possibly coincidentally, associated with"


# below this, a path isn't worth reporting at all — narrating it
# would just be dressing up noise as an answer
MIN_REPORTABLE_ENERGY = 0.04


def find_association_path(brain, start, end, decay_rate=0.8, threshold=0.02, max_depth=8):
    """
    Looks for the strongest association path FROM `start` TO `end`
    through the existing activation graph. Returns a dict:

        {
            "found": bool,
            "path": [start, ..., end] or [],
            "end_energy": float,
        }

    Read-only, RAM-only (same as activation.py) — nothing here is
    saved to disk or modifies the brain.
    """

    start = start.lower().strip()
    end = end.lower().strip()

    if start not in brain.cells or end not in brain.cells:

        return {"found": False, "path": [], "end_energy": 0.0}

    graph = spread(
        brain, start,
        decay_rate=decay_rate,
        threshold=threshold,
        max_depth=max_depth,
    )

    node_data = graph.nodes.get(end)

    if node_data is None or node_data["energy"] < MIN_REPORTABLE_ENERGY:

        graph.clear()

        return {"found": False, "path": [], "end_energy": 0.0}

    path = graph.path_to(end)
    end_energy = node_data["energy"]

    graph.clear()

    return {"found": True, "path": path, "end_energy": end_energy}


def explain_association(brain, start, end, **spread_kwargs):
    """
    The main entry point: explains (in hedged, honest language) how
    `start` relates to `end` through the graph, or says plainly that
    no meaningful connection was found.
    """

    result = find_association_path(brain, start, end, **spread_kwargs)

    if not result["found"]:

        return (
            f"I don't see a meaningful connection between '{start}' and "
            f"'{end}' in what I've learned so far."
        )

    path = result["path"]
    confidence = _confidence_label(result["end_energy"])

    if len(path) == 2:

        return f"'{start}' is {confidence} '{end}' directly."

    chain_str = " -> ".join(path)

    return (
        f"'{start}' is {confidence} '{end}', through the chain: {chain_str}. "
        f"This is an association the brain has noticed, not a verified fact."
    )


def why_related(brain, concept, top_n=3, **spread_kwargs):
    """
    Open-ended version: instead of asking about a specific target,
    finds the brain's top few strongest associations FROM `concept`
    and narrates each as a short reasoning chain. This is the
    closest match to the roadmap's own example ("food -> eat ->
    alive") — given "food", what does the brain associate it with,
    and through what path.
    """

    concept = concept.lower().strip()

    if concept not in brain.cells:

        return [f"I don't know the word '{concept}' yet."]

    graph = spread(brain, concept, **spread_kwargs)
    ranked = graph.ranked()

    explanations = []

    for name, energy, _depth in ranked:

        if energy < MIN_REPORTABLE_ENERGY:

            break

        if len(explanations) >= top_n:

            break

        path = graph.path_to(name)
        confidence = _confidence_label(energy)

        if len(path) == 2:

            explanations.append(f"'{concept}' is {confidence} '{name}'.")

        else:

            chain_str = " -> ".join(path)
            explanations.append(f"'{concept}' is {confidence} '{name}', via: {chain_str}.")

    graph.clear()

    if not explanations:

        return [f"Nothing strongly associated with '{concept}' yet."]

    return explanations


def show_why_related(brain, concept, top_n=3, **spread_kwargs):

    print()
    print("=" * 40)
    print(f"COMMON SENSE / WHY: '{concept}'")
    print("=" * 40)

    for line in why_related(brain, concept, top_n=top_n, **spread_kwargs):

        print(" ", line)
