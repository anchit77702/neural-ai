"""
converse.py

Fuller Conversation Engine (#40), first real version.

Core ideas:

1. LAZY NEURON LOADING
   Instead of loading all 419 neurons into RAM at session start,
   only the "always-awake" set (function words + grammar hubs) is
   loaded upfront. When you ask about "dog", only dog and its
   depth-1 neighbors are pulled from disk into RAM. Follow-up
   questions add more neurons on top. RAM grows across the
   conversation but starts tiny.

   This matches the biological intuition: not every memory cell
   fires when you start thinking — only the relevant neighborhood
   lights up, and associated concepts come online as the thought
   develops.

2. MULTI-TURN CONTEXT
   The session remembers:
     - last_concept: most recently discussed concept
     - last_response: what was just said (for "why?" follow-ups)
     - loaded_names: which neurons are currently in RAM
   Context grows per turn, never resets within a session.

3. STATIC FOLLOW-UP SYNTAX (will become dynamic later)
   Short, unambiguous triggers for continuing a conversation:
     "?"          -> why does the last answer make sense?
     "why?"       -> same
     "more"       -> more associations for the current topic
     "and?"       -> open-ended continuation
     "what else?" -> same as "more"

   These are explicit for now — dynamic detection of implicit
   follow-ups (e.g. bare "why" without "?") is a future update.

4. NO RESPONSE VARIATION YET
   Deliberately deferred — the vocabulary is too small to vary
   phrasing without sounding broken. Flagged for after the next
   two intelligence-boosting updates.
"""

import os
import json

from cell import Cell
from inference import infer_chain, explain_chain
from sentence import build_sentence, find_adjectives
from common_sense import explain_association, why_related
from activation import spread
from experience import is_known_verb


# ---- always-awake sets ----
# loaded unconditionally at session start, never evicted

ALWAYS_AWAKE_FUNCTION_WORDS = {
    "a", "an", "the",
    "i", "you", "he", "she", "it", "we", "they",
    "and", "but", "or", "because",
    "in", "on", "at", "to", "from", "with", "near", "under",
}

ALWAYS_AWAKE_GRAMMAR_HUBS = {
    "noun", "verb", "number", "color", "size", "quality",
    "thing", "feeling", "temperature", "texture", "age",
    "speed", "taste", "shape",
}

ALWAYS_AWAKE = ALWAYS_AWAKE_FUNCTION_WORDS | ALWAYS_AWAKE_GRAMMAR_HUBS

# static follow-up triggers (exact match, lowercased)
FOLLOWUP_MORE   = {"more", "what else?", "what else", "and?", "and"}
FOLLOWUP_WHY    = {"?", "why?"}


class Session:
    """
    Holds one conversation's state. Owns a lightweight brain view
    (just the neurons loaded so far), not the full Brain object —
    the full Brain is only used for disk reads during lazy loading.
    """

    def __init__(self, memory_dir="memory"):

        self.memory_dir = memory_dir
        self.cells = {}           # name -> Cell, grows per turn
        self.loaded_names = set() # tracks what's in RAM to avoid re-reads

        self.last_concept = None  # most recently discussed concept name
        self.last_response = ""   # most recently generated response text
        self.turn_count = 0

        self._load_always_awake()

    # ------------------------------------------------------------------
    # LAZY LOADING
    # ------------------------------------------------------------------

    def _cell_path(self, name):

        safe = name.lower().strip().replace(" ", "_")

        return os.path.join(self.memory_dir, f"{safe}.json")

    def _load_one(self, name):
        """
        Loads a single neuron from disk into self.cells if not
        already present. Safe to call on unknown names — if the
        file doesn't exist, it does nothing.
        """

        name = name.lower()

        if name in self.loaded_names:

            return

        path = self._cell_path(name)

        if not os.path.isfile(path):

            return

        with open(path, "r") as f:

            data = json.load(f)

        cell = Cell.from_dict(data)

        self.cells[name] = cell
        self.loaded_names.add(name)

    def _load_always_awake(self):

        for name in ALWAYS_AWAKE:

            self._load_one(name)

    def load_neighborhood(self, concept, depth=1):
        """
        Loads `concept` and all its depth-`depth` neighbors from disk
        into RAM. Currently only depth-1 is used (direct links) — this
        is the "question asked, light up the immediate neighborhood"
        step. Deeper neighborhoods load on follow-up turns as new
        concepts come up.
        """

        concept = concept.lower()

        self._load_one(concept)

        cell = self.cells.get(concept)

        if cell is None or depth < 1:

            return

        # load all direct neighbors: external links, internal links,
        # is-a targets — anything this neuron points at
        all_neighbors = (
            list(cell.links.keys())
            + list(cell.internal_links.keys())
            + list(cell.is_a_links.keys())
        )

        for neighbor in all_neighbors:

            self._load_one(neighbor)

        # also load the experience actions for this concept, since
        # "what has dog done" needs the verb cells (chase, catch...)
        # to be present for is_known_verb() checks to work
        exp_path = os.path.join(self.memory_dir, "experiences")

        if os.path.isdir(exp_path):

            for fname in os.listdir(exp_path):

                if not fname.endswith(".json"):

                    continue

                with open(os.path.join(exp_path, fname)) as f:

                    exp_data = json.load(f)

                if exp_data.get("subject") == concept:

                    if exp_data.get("action"):

                        self._load_one(exp_data["action"])

                    if exp_data.get("obj"):

                        self._load_one(exp_data["obj"])

    def ram_summary(self):

        return f"{len(self.cells)} neurons in RAM ({len(self.loaded_names)} loaded)"

    # ------------------------------------------------------------------
    # CONCEPT EXTRACTION (mirrors talk.py's extract_concept but uses
    # self.cells instead of a full Brain.cells dict)
    # ------------------------------------------------------------------

    FILLER = {
        "a", "an", "the", "what", "whats", "is", "are", "tell",
        "me", "about", "describe", "explain", "who", "you", "know",
        "of", "does", "has", "did", "do", "done", "related",
        "relate", "relates", "connected", "to", "why", "how",
    }

    def _extract_concept(self, text):

        words = [w.strip(".,!?'\"") for w in text.lower().split()]
        candidates = [w for w in words if w and w not in self.FILLER]

        for w in candidates:

            if w in self.cells:

                return w

        # not in RAM yet — candidate still worth returning so we can
        # try loading it from disk
        return candidates[0] if candidates else None

    def _extract_two_concepts(self, text):

        words = [w.strip(".,!?'\"") for w in text.lower().split()]
        candidates = [w for w in words if w and w not in self.FILLER and w != "why"]
        known = [w for w in candidates if w in self.cells]

        if len(known) >= 2:

            return known[0], known[-1]

        if len(candidates) >= 2:

            return candidates[0], candidates[-1]

        return None, None

    # ------------------------------------------------------------------
    # INTENT CLASSIFICATION
    # ------------------------------------------------------------------

    def _classify(self, text):

        lowered = text.lower().strip()

        if lowered in FOLLOWUP_WHY:

            return "followup_why"

        if lowered in FOLLOWUP_MORE:

            return "followup_more"

        if lowered.startswith("why"):

            return "why"

        if lowered.startswith(("what does", "what has", "what did")):

            return "what_does"

        if lowered.startswith("what"):

            return "what_is"

        if lowered.startswith(("tell me about", "describe", "explain")):

            return "describe"

        return "describe"

    # ------------------------------------------------------------------
    # EXPERIENCE QUERIES (needs its own reader since we're not using
    # a full Brain object with ExperienceStore attached)
    # ------------------------------------------------------------------

    def _experiences_for(self, concept):

        concept = concept.lower()
        exp_path = os.path.join(self.memory_dir, "experiences")

        if not os.path.isdir(exp_path):

            return []

        matches = []

        for fname in os.listdir(exp_path):

            if not fname.endswith(".json"):

                continue

            with open(os.path.join(exp_path, fname)) as f:

                d = json.load(f)

            if d.get("subject") == concept:

                matches.append(d)

        return sorted(matches, key=lambda x: x.get("weight", 1), reverse=True)

    # ------------------------------------------------------------------
    # RESPONSE BUILDING
    # (reuses the same engines as talk.py, but passes self.cells
    # wrapped in a lightweight duck-typed proxy instead of a Brain)
    # ------------------------------------------------------------------

    def _make_proxy(self):
        """
        Creates a minimal proxy object that lets inference.py /
        sentence.py / common_sense.py / activation.py work against
        self.cells (the lazy-loaded subset) instead of a full Brain.
        These engines only need brain.cells — nothing else from Brain.
        """

        proxy = type("BrainProxy", (), {})()
        proxy.cells = self.cells

        return proxy

    def _build_response(self, intent, concept):
        """
        Assembles the actual response for a given intent and concept,
        using the lazy-loaded RAM contents. Mirrors talk.py's respond()
        but without importing it — avoids circular dependency since
        we're replacing talk.py for converse sessions.
        """

        proxy = self._make_proxy()

        if intent == "what_does":

            events = self._experiences_for(concept)

            if not events:

                return f"I don't know of anything {concept} has done."

            parts = [f"{e['subject']} {e['action']}" + (f" {e['obj']}" if e.get("obj") else "") for e in events[:5]]

            return f"{concept} has: " + "; ".join(parts) + "."

        if intent == "what_is":

            chain = infer_chain(proxy, concept)
            explanation = explain_chain(chain)

            if explanation:

                return explanation

            return build_sentence(proxy, concept)

        # default: describe
        sentence = build_sentence(proxy, concept)

        # related concepts — only from what's already in RAM
        graph = spread(proxy, concept)
        ranked = graph.ranked()
        graph.clear()

        adj_used = {w for w, _ in find_adjectives(proxy, concept)}
        ranked = sorted(ranked, key=lambda item: (item[2], -item[1]))
        related = [
            n for n, _e, _d in ranked
            if n not in adj_used
            and n != concept
            and n not in ALWAYS_AWAKE_FUNCTION_WORDS
        ][:5]

        if related:

            return f"{sentence} It makes me think of: {', '.join(related)}."

        return sentence

    # ------------------------------------------------------------------
    # MAIN TURN HANDLER
    # ------------------------------------------------------------------

    def turn(self, user_input):
        """
        Processes one conversational turn. Returns the response string.
        Lazy-loads neurons as needed, updates context.
        """

        self.turn_count += 1

        text = user_input.strip()
        lowered = text.lower().strip()

        if not text:

            return "Ask me something."

        intent = self._classify(text)

        # ---- static follow-up: why? ----
        if intent == "followup_why":

            if not self.last_concept:

                return "I'm not sure what to explain — ask me about something first."

            proxy = self._make_proxy()

            # filter function words from why_related output since
            # "dog is associated with 'the'" is noise not insight
            raw = why_related(proxy, self.last_concept, top_n=4)

            filtered = [
                line for line in raw
                if not any(
                    f"'{w}'" in line
                    for w in ALWAYS_AWAKE_FUNCTION_WORDS
                )
            ][:2]

            if not filtered:

                return f"I can't find meaningful associations for '{self.last_concept}' right now."

            label = f"About '{self.last_concept}'"

            return label + ": " + " ".join(filtered)

        # ---- static follow-up: more / and? ----
        if intent == "followup_more":

            if not self.last_concept:

                return "I'm not sure what to continue — ask me about something first."

            self.load_neighborhood(self.last_concept, depth=1)

            proxy = self._make_proxy()
            graph = spread(proxy, self.last_concept)
            ranked = graph.ranked()
            graph.clear()

            ranked = sorted(ranked, key=lambda item: (item[2], -item[1]))

            # exclude function words and anything already in the
            # last response so "more" actually adds information
            last_words = set(self.last_response.lower().split())
            adj_used = {w for w, _ in find_adjectives(proxy, self.last_concept)}
            excluded = last_words | adj_used | ALWAYS_AWAKE_FUNCTION_WORDS

            extra = [
                n for n, _e, _d in ranked
                if n not in excluded and n != self.last_concept
            ][:5]

            if not extra:

                return f"I don't have much more on '{self.last_concept}' right now."

            return f"More about '{self.last_concept}': " + ", ".join(extra) + "."

        # ---- why is X related to Y ----
        if intent == "why":

            concept_a, concept_b = self._extract_two_concepts(text)

            if not concept_a or not concept_b or concept_a == concept_b:

                return "Ask me \"why is X related to Y\" with two different words."

            self.load_neighborhood(concept_a)
            self.load_neighborhood(concept_b)

            if concept_a not in self.cells:

                return f"I don't know the word '{concept_a}' yet."

            if concept_b not in self.cells:

                return f"I don't know the word '{concept_b}' yet."

            proxy = self._make_proxy()
            response = explain_association(proxy, concept_a, concept_b)

            self.last_concept = concept_a
            self.last_response = response

            return response

        # ---- single-concept intents ----
        concept = self._extract_concept(text)

        if concept is None:

            return "Ask me about something — a word, or \"what is X\"."

        # try to load from disk if not in RAM yet
        if concept not in self.cells:

            self.load_neighborhood(concept)

        if concept not in self.cells:

            return f"I don't know the word '{concept}' yet."

        # load depth-1 neighborhood for this concept
        self.load_neighborhood(concept)

        response = self._build_response(intent, concept)

        self.last_concept = concept
        self.last_response = response

        return response
