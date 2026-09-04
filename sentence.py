"""
sentence.py

Sentence Construction (#37).

Generates a real descriptive sentence about a concept by reading
its actual graph data — not a fixed template with blanks filled in.

How it decides what's an "adjective" worth including:
A concept's links/internal_links are generic associations (could be
anything). To find genuine descriptive properties, this looks at
each linked word and checks whether THAT word itself is tagged
under a known descriptive category (color, size, taste, feeling,
temperature, texture, age, quality, speed) via its own links or
is_a_links. If "red" links to "color", red counts as a usable
adjective for whatever points to it.

This means the sentence is only ever as rich as what's actually in
the graph — a concept with no tagged properties gets a short,
honest sentence instead of a fabricated one.

Read-only against the Brain. Never modifies the graph.
"""

from inference import infer_chain


# the grammar categories we recognize as "descriptive" rather than
# structural (noun/verb/pronoun etc. are not adjectives)
DESCRIPTIVE_CATEGORIES = {
    "color", "size", "feeling", "temperature",
    "texture", "age", "quality", "speed", "taste",
}

# function-word categories — these should never be listed as a
# "member" of a hub category. "the" co-occurring with "school" in a
# sentence doesn't make "the" a kind of school.
FUNCTION_WORD_CATEGORIES = {
    "article", "pronoun", "preposition", "conjunction",
}


def _is_function_word(brain, word):

    cell = brain.cells.get(word)

    if cell is None:

        return False

    # check typed IS_A links first, then legacy links as fallback
    all_cats = set(cell.is_a_links.keys()) | set(cell.links.keys())

    return bool(FUNCTION_WORD_CATEGORIES & all_cats)


def _category_of(brain, word):
    """
    Returns the descriptive category a word belongs to, if any.
    Checks typed links first (is_a_links, is_links), then
    legacy links as fallback during migration.
    e.g. "red IS color" or "red ISA color" or legacy "red color"
    """

    cell = brain.cells.get(word)

    if cell is None:

        return None

    for category in DESCRIPTIVE_CATEGORIES:

        if (category in cell.is_a_links
                or category in cell.is_links
                or category in cell.links):  # legacy fallback

            return category

    return None


def find_adjectives(brain, concept_name, max_adjectives=4):
    """
    Finds descriptive properties of a concept for sentence building.

    Priority:
    1. Typed IS links (is_links) — these are explicit, reliable
       property facts taught with "X IS quality" syntax.
    2. Inherited IS properties via the ISA chain.
    3. Legacy links scan (fallback for pre-migration data only).

    Internal links are deliberately excluded — those are hub members
    (e.g. verb's internal links are all the verbs), not properties.
    """

    from inference import inherit

    cell = brain.cells.get(concept_name)

    if cell is None:

        return []

    found = []
    seen = set()

    # 1. Typed IS links — most reliable
    for word, weight in cell.is_links.items():

        if len(found) >= max_adjectives:

            break

        category = _category_of(brain, word)

        if category and word not in seen:

            found.append((word, category))
            seen.add(word)

    # 2. Inherited IS properties via ISA chain
    if len(found) < max_adjectives:

        try:

            properties, _ = inherit(brain, concept_name)

            for prop, (source, _) in properties.items():

                if len(found) >= max_adjectives:

                    break

                if prop in seen:

                    continue

                category = _category_of(brain, prop)

                if category:

                    found.append((prop, category))
                    seen.add(prop)

        except (TypeError, ValueError):

            pass

    # 3. Legacy link scan (fallback — only fires if no typed IS data)
    if not found:

        for word in cell.links:

            if len(found) >= max_adjectives:

                break

            category = _category_of(brain, word)

            if category and word not in seen:

                found.append((word, category))
                seen.add(word)

    return found[:max_adjectives]


def cell_has_members(brain, concept_name, min_members=3):
    """
    True if this concept is a hub with real members (i.e. it has
    internal_links — things consolidate() found pointing TO it).
    Used as a fallback so hub concepts like "noun" or "nature" get
    an honest, useful sentence instead of a false "I don't know".
    """

    cell = brain.cells.get(concept_name)

    if cell is None:

        return False

    return len(cell.internal_links) >= min_members


def top_members(brain, concept_name, limit=4):
    """
    Returns the most strongly-linked members of a hub concept,
    e.g. top_members(brain, "noun") -> ["cat", "dog", "boy", "girl"].
    Function words (the, a, is, and, ...) are filtered out — they
    can end up in internal_links from sentence co-occurrence, but
    they're never genuinely "a kind of" the hub.
    """

    cell = brain.cells.get(concept_name)

    if cell is None:

        return []

    ranked = sorted(cell.internal_links.items(), key=lambda item: item[1], reverse=True)

    members = [
        name for name, _weight in ranked
        if not _is_function_word(brain, name)
    ]

    return members[:limit]


def build_sentence(brain, concept_name):
    """
    Builds one descriptive sentence about a concept from its actual
    graph data. Degrades gracefully:

    - is-a chain + adjectives found  -> "apple is a sweet, red fruit."
    - is-a chain, no adjectives      -> "apple is a fruit."
    - no is-a chain, adjectives only -> "apple is sweet and red."
    - neither                        -> honest "I don't know enough
                                          about X yet" message.
    """

    concept_name = concept_name.lower().strip()

    if concept_name not in brain.cells:

        return f"I don't know the word '{concept_name}' yet."

    chain = infer_chain(brain, concept_name)
    category = chain[1] if len(chain) >= 2 else None

    adjectives = find_adjectives(brain, concept_name)
    adjective_words = [word for word, _cat in adjectives]

    if category and adjective_words:

        adj_phrase = ", ".join(adjective_words)

        return f"{concept_name} is a {adj_phrase} {category}."

    if category and not adjective_words:

        return f"{concept_name} is a {category}."

    if not category and adjective_words:

        if len(adjective_words) == 1:

            adj_phrase = adjective_words[0]

        else:

            adj_phrase = ", ".join(adjective_words[:-1]) + f" and {adjective_words[-1]}"

        return f"{concept_name} is {adj_phrase}."

    # no is-a chain, no adjectives — but this might still be a real
    # hub/category concept (e.g. "noun", "verb", "nature") that has
    # many members even though it has no properties of its own and
    # nothing else calls it a category via "isa". Say what we
    # genuinely know instead of claiming ignorance.
    if cell_has_members(brain, concept_name):

        members = top_members(brain, concept_name, limit=4)
        member_phrase = ", ".join(members)

        return f"{concept_name} is a category that includes things like {member_phrase}."

    return f"I don't know enough about '{concept_name}' yet to describe it."


def show_sentence(brain, concept_name):

    print()
    print("=" * 40)
    print(f"SENTENCE CONSTRUCTION: '{concept_name}'")
    print("=" * 40)

    sentence = build_sentence(brain, concept_name)

    print(sentence)

    # show the raw ingredients too, so it's clear this wasn't a
    # fixed template — it's traceable back to real graph data
    chain = infer_chain(brain, concept_name)
    adjectives = find_adjectives(brain, concept_name)

    if len(chain) >= 2 or adjectives:

        print()
        print("  (built from: is-a chain =", chain, ", adjectives =", adjectives, ")")
