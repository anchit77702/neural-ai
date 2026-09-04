"""
experience.py

Experience-Based Learning (#32).

Distinguishes EVENTS from PROPERTIES. Up to now, "dog bark" (a
static, always-true property) and "dog chase cat" (something that
happens, possibly repeatedly, between two specific concepts) were
stored identically as generic links — indistinguishable once saved.

An Experience is a separate kind of record: subject + action +
object (object optional, for intransitive events like "bird fly").
It's not owned by one Cell the way a property is; it's a relationship
BETWEEN concepts, so it gets its own storage, one file per
experience, the same pattern as Cell.

Detection: a line is treated as an event if its middle word is a
KNOWN VERB (tagged via "word isa verb" or "word verb" in training
data) AND the line has exactly 2 or 3 words (subject [verb] /
subject verb object). This deliberately reuses the verb category
that already exists rather than guessing from sentence shape alone
— a word has to be explicitly taught as a verb before any sentence
using it gets treated as an event.

Persistence mirrors Cell: one JSON file per experience, in an
experiences/ folder, loaded on wake_up(), saved on sleep().
"""

import os
import json


class Experience:

    def __init__(self, subject, action, obj=None, sequence=0):

        self.subject = subject.lower()
        self.action = action.lower()
        self.obj = obj.lower() if obj else None
        self.sequence = sequence  # the Nth experience ever recorded
        self.weight = 1  # how many times this exact event was taught

    def key(self):
        """
        Unique identity for this event TYPE (not occurrence). Two
        lines "dog chase cat" taught twice are the same experience,
        reinforced — not two different experiences.
        """

        return (self.subject, self.action, self.obj)

    def describe(self):

        if self.obj:

            return f"{self.subject} {self.action} {self.obj}"

        return f"{self.subject} {self.action}"

    def to_dict(self):

        return {
            "subject": self.subject,
            "action": self.action,
            "obj": self.obj,
            "sequence": self.sequence,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data):

        exp = cls(
            data["subject"],
            data["action"],
            data.get("obj"),
            data.get("sequence", 0),
        )

        exp.weight = data.get("weight", 1)

        return exp


def is_known_verb(brain, word):
    """
    True if `word` has been explicitly tagged as a verb, either via
    "word isa verb" or the plain-link form "word verb". Reuses
    exactly the same tagging the rest of the brain already uses —
    no new vocabulary mechanism introduced.
    """

    cell = brain.cells.get(word)

    if cell is None:

        return False

    return "verb" in cell.is_a_links or "verb" in cell.links


def is_event_line(brain, words):
    """
    Decides whether a (subject, ...) word list looks like an event
    rather than a property line. Requires:
      - 2 or 3 words total (subject+verb, or subject+verb+object)
      - the SECOND word specifically must be a known verb

    A property line like "dog bark pet" has 3 words too, but "bark"
    would need to be a known verb for this to misfire — and "bark"
    legitimately IS tagged as a verb, so "dog bark" is correctly
    treated as an event ("dog barks") rather than a property in this
    design. This is a real, deliberate tradeoff: some lines that were
    written as properties may now be read as light events if their
    second word happens to be verb-tagged. That's acceptable because
    it's MORE correct, not less — "dog bark" really is describing an
    action, not a static trait like "dog big".
    """

    if len(words) not in (2, 3):

        return False

    return is_known_verb(brain, words[1])


class ExperienceStore:
    """
    Holds and persists all experiences for a Brain. Created and
    owned alongside a Brain instance, same lifecycle (wake/sleep).
    """

    def __init__(self, experience_dir="memory/experiences"):

        self.experience_dir = experience_dir
        self.experiences = {}  # key() -> Experience
        self.next_sequence = 0

    def record(self, subject, action, obj=None):
        """
        Records an event. If this exact (subject, action, obj) was
        already recorded before, reinforces its weight instead of
        creating a duplicate — same no-duplication principle as Cell.
        """

        candidate = Experience(subject, action, obj, self.next_sequence)
        key = candidate.key()

        if key in self.experiences:

            self.experiences[key].weight += 1
            return self.experiences[key]

        self.experiences[key] = candidate
        self.next_sequence += 1

        return candidate

    def for_subject(self, subject):
        """
        All experiences where `subject` is the one acting. E.g.
        for_subject("dog") -> ["dog chase cat", "dog catch ball", ...]
        """

        subject = subject.lower()

        matches = [
            exp for exp in self.experiences.values()
            if exp.subject == subject
        ]

        return sorted(matches, key=lambda e: e.weight, reverse=True)

    def for_object(self, obj):
        """
        All experiences where `obj` is on the receiving end. E.g.
        for_object("cat") -> ["dog chase cat", ...]
        """

        obj = obj.lower()

        matches = [
            exp for exp in self.experiences.values()
            if exp.obj == obj
        ]

        return sorted(matches, key=lambda e: e.weight, reverse=True)

    def for_action(self, action):
        """
        All experiences involving a specific action, regardless of
        who's doing it. E.g. for_action("chase") -> every chase event.
        """

        action = action.lower()

        matches = [
            exp for exp in self.experiences.values()
            if exp.action == action
        ]

        return sorted(matches, key=lambda e: e.weight, reverse=True)

    # ---------------------
    # PERSISTENCE
    # ---------------------

    def _path_for(self, sequence):

        return os.path.join(self.experience_dir, f"exp_{sequence:04d}.json")

    def wake_up(self):

        if not os.path.isdir(self.experience_dir):

            return

        loaded = 0
        max_sequence = -1

        for filename in os.listdir(self.experience_dir):

            if not filename.endswith(".json"):

                continue

            filepath = os.path.join(self.experience_dir, filename)

            with open(filepath, "r") as f:

                data = json.load(f)

            exp = Experience.from_dict(data)

            self.experiences[exp.key()] = exp
            max_sequence = max(max_sequence, exp.sequence)
            loaded += 1

        self.next_sequence = max_sequence + 1

        if loaded:

            print(f"Loaded {loaded} experience(s) from '{self.experience_dir}/'.")

    def sleep(self):

        if not self.experiences:

            return

        os.makedirs(self.experience_dir, exist_ok=True)

        saved = 0

        for exp in self.experiences.values():

            filepath = self._path_for(exp.sequence)

            with open(filepath, "w") as f:

                json.dump(exp.to_dict(), f, indent=2)

            saved += 1

        print(f"{saved} experience(s) saved to '{self.experience_dir}/'.")
