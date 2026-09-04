"""
talk.py

Conversation Engine (#40), basic version.

This does NOT add new reasoning. It's a thin router: it looks at
what you typed, figures out what kind of question it is, and calls
the existing engines (inference.py, sentence.py, activation.py) to
build one combined, readable answer — instead of you needing to
know which separate script to run.

Supported input shapes:
    "what is a dog"      -> is-a chain + descriptive sentence
    "what's an apple"    -> same
    "tell me about cat"  -> descriptive sentence + related concepts
    "describe lion"      -> same
    "apple"              -> bare word, same as "tell me about"
    "quit" / "exit"      -> ends the session

Everything here is read-only against the Brain.
"""

import sys

from brain import Brain
from inference import infer_chain, explain_chain
from sentence import build_sentence, find_adjectives
from activation import spread
from common_sense import explain_association, why_related


# words stripped out when figuring out which concept the person
# actually means — reuses the same function-word vocabulary the
# brain itself was taught (article, pronoun, question words)
FILLER_WORDS = {
    "a", "an", "the",
    "what", "whats", "what's", "is", "are",
    "tell", "me", "about", "describe", "explain",
    "who", "you", "know", "of",
    "does", "has", "did", "do", "done",
    "related", "relate", "relates", "connected", "connect", "to",
}

EXIT_WORDS = {"quit", "exit", "q", "bye", "goodbye"}


def extract_concept(brain, user_input):
    """
    Strips filler words from the input to find the concept being
    asked about. Returns the first remaining word that the brain
    actually recognizes, or the first remaining word at all if none
    are recognized (so we can still give an honest "I don't know
    that word" response naming the right word).
    """

    words = [w.strip(".,!?'\"") for w in user_input.lower().split()]
    candidates = [w for w in words if w and w not in FILLER_WORDS]

    if not candidates:

        return None

    for word in candidates:

        if word in brain.cells:

            return word

    return candidates[0]


def extract_two_concepts(brain, user_input):
    """
    For "why" questions specifically: pulls out TWO concepts instead
    of one, e.g. "why is apple related to food" -> ("apple", "food").
    Takes the first and last known concepts found in the stripped
    input, since "why" questions are short enough that this is
    reliable without real parsing.
    """

    words = [w.strip(".,!?'\"") for w in user_input.lower().split()]
    candidates = [w for w in words if w and w not in FILLER_WORDS and w != "why"]

    known = [w for w in candidates if w in brain.cells]

    if len(known) >= 2:

        return known[0], known[-1]

    if len(candidates) >= 2:

        return candidates[0], candidates[-1]

    return None, None


def classify_intent(user_input):
    """
    Very small intent classifier based on sentence shape, not a
    learned model — just enough to decide which engines to call.
    """

    lowered = user_input.lower().strip()

    # checked first — "why" questions are structurally different
    # from everything else (need TWO concepts, not one), and use
    # common_sense.py instead of inference.py/sentence.py
    if lowered.startswith("why"):

        return "why"

    # checked BEFORE the generic "what" prefix below, since "what
    # does X do" / "what has X done" also start with "what" but ask
    # about EXPERIENCES (#32), not the is-a/category question
    # "what is X" asks.
    if lowered.startswith(("what does", "what has", "what did")):

        return "what_does"

    if lowered.startswith("what"):

        return "what_is"

    if lowered.startswith(("tell me about", "describe", "explain")):

        return "describe"

    # bare word or anything else defaults to "describe" — this is
    # the most common way the brain has actually been queried so far
    return "describe"


def related_concepts(brain, concept, limit=5):
    """
    Uses the activation engine to find what else comes to mind,
    for the "describe" response's closing line.

    Re-sorts by (depth, then energy) rather than trusting the
    activation engine's raw energy-only ranking. For high-branching
    hubs (e.g. "verb" with 37 children), per-neighbor energy gets
    dampened so much that depth-1 and depth-2 nodes can end up with
    near-identical or tied energy — which can let a distant, weakly
    related word like "milk" outrank or tie with an actual direct
    member like "run". Depth-first sorting keeps direct associations
    ahead of indirect ones, which matches what a person would
    actually expect "comes to mind first".
    """

    graph = spread(brain, concept)

    ranked = graph.ranked()
    graph.clear()

    ranked = sorted(ranked, key=lambda item: (item[2], -item[1]))

    return [name for name, _energy, _depth in ranked[:limit]]


def respond(brain, user_input):
    """
    Builds one reply string for a line of input. This is the actual
    router — everything else in this file supports it.
    """

    intent = classify_intent(user_input)

    # handled BEFORE the single-concept extraction below, since "why"
    # questions need TWO concepts, not one — extract_concept would
    # only ever find one and give a wrong/confusing answer.
    if intent == "why":

        concept_a, concept_b = extract_two_concepts(brain, user_input)

        if concept_a is None or concept_b is None or concept_a == concept_b:

            return "Ask me \"why is X related to Y\" with two different words."

        if concept_a not in brain.cells:

            return f"I don't know the word '{concept_a}' yet."

        if concept_b not in brain.cells:

            return f"I don't know the word '{concept_b}' yet."

        return explain_association(brain, concept_a, concept_b)

    concept = extract_concept(brain, user_input)

    if concept is None:

        return "Ask me about something — a word, or \"what is X\"."

    if concept not in brain.cells:

        return f"I don't know the word '{concept}' yet."

    if intent == "what_does":

        events = brain.experiences.for_subject(concept)

        if not events:

            return f"I don't know of anything {concept} has done."

        descriptions = [e.describe() for e in events[:5]]

        return f"{concept} has: " + "; ".join(descriptions) + "."

    if intent == "what_is":

        chain = infer_chain(brain, concept)
        explanation = explain_chain(chain)

        if explanation:

            return explanation

        # no is-a chain known — fall back to the descriptive sentence
        return build_sentence(brain, concept)

    # intent == "describe" (also the default for bare words)
    sentence = build_sentence(brain, concept)

    adjectives_used = {word for word, _cat in find_adjectives(brain, concept)}

    related = related_concepts(brain, concept)
    related = [name for name in related if name not in adjectives_used and name != concept]

    if related:

        related_str = ", ".join(related)

        return f"{sentence} It makes me think of: {related_str}."

    return sentence


def main():

    brain = Brain(memory_dir="memory")
    brain.wake_up()

    if not brain.cells:

        print("Brain has no memory yet. Run trainer.py first.")
        return

    if len(sys.argv) > 1:

        user_input = " ".join(sys.argv[1:])
        print(respond(brain, user_input))
        return

    print()
    print("Talk to the brain. Try \"what is a dog\" or just \"apple\". Type 'quit' to exit.")

    while True:

        user_input = input("\nyou> ").strip()

        if not user_input:

            continue

        if user_input.lower() in EXIT_WORDS:

            print("brain> Okay, going back to sleep.")
            break

        reply = respond(brain, user_input)

        print("brain>", reply)


if __name__ == "__main__":

    main()
