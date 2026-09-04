import os
import json
import hashlib

from cell import Cell
from experience import ExperienceStore, is_event_line


class Brain:

    def __init__(self, memory_dir="memory"):

        self.cells = {}
        self.memory_dir = memory_dir

        self.experiences = ExperienceStore(
            experience_dir=os.path.join(memory_dir, "experiences")
        )

        # tracks which cell names were actually used (taught or
        # referenced) THIS session, so sleep() knows which ones to
        # leave alone vs. which ones to slowly decay (#35).
        self.touched_this_session = set()

        # tracks which training files (by content hash) have already
        # been applied, so accidentally re-running the same file
        # doesn't silently double every fact in it. Loaded fresh in
        # wake_up(), saved in sleep(). {filename: hash}
        self.training_log = {}

    # ---------------------
    # BASIC ACCESS
    # ---------------------

    def get(self, name):

        name = name.lower()

        if name not in self.cells:

            self.cells[name] = Cell(name)

        return self.cells[name]

    # ---------------------
    # PHASE 1: EXTERNAL LEARNING
    # ---------------------

    # all recognised typed keywords — must be exactly the second
    # word of a 3-word line (or used in :: syntax for events)
    TYPED_KEYWORDS = {
        "ISA", "IS", "LIKE", "LEADS",
        "IS_NOT", "ISA_NOT", "LIKE_NOT",
    }

    def learn(self, line):

        line = line.strip()

        if line == "":

            return

        # preserve case for keyword detection, then lowercase concepts
        words_raw = line.split()
        words = [w.lower() for w in words_raw]

        # -------------------------------------------------------
        # EXPLICIT EXPERIENCE SYNTAX: "dog :: chase :: cat"
        # -------------------------------------------------------
        if "::" in words_raw:

            parts = line.split("::")
            parts = [p.strip() for p in parts]

            if len(parts) in (2, 3) and all(parts):

                subject_name = parts[0].split()[0].lower() if parts[0].split() else None
                action_name = parts[1].split()[0].lower() if parts[1].split() else None
                object_name = parts[2].split()[0].lower() if len(parts) == 3 and parts[2].split() else None

                if subject_name and action_name:

                    subject = self.get(subject_name)
                    action = self.get(action_name)

                    action.connect_is_a("verb")

                    subject.activate()
                    action.activate()

                    self.touched_this_session.add(subject_name)
                    self.touched_this_session.add(action_name)

                    if object_name:

                        obj = self.get(object_name)
                        obj.activate()
                        self.touched_this_session.add(object_name)

                    self.experiences.record(subject_name, action_name, object_name)

                    return

            print(f"WARNING: malformed '::' syntax: {line!r}")

        # -------------------------------------------------------
        # TYPED RELATIONSHIP KEYWORDS (3-word form: X KEYWORD Y)
        # keyword is case-insensitive but must be exact
        # -------------------------------------------------------
        if len(words_raw) == 3 and words_raw[1].upper() in self.TYPED_KEYWORDS:

            concept_name = words[0]
            keyword = words_raw[1].upper()
            target_name = words[2].lower()

            concept = self.get(concept_name)
            target = self.get(target_name)

            concept.activate()
            target.activate()

            self.touched_this_session.add(concept_name)
            self.touched_this_session.add(target_name)

            if keyword == "ISA":

                concept.connect_is_a(target_name)

            elif keyword == "IS":

                concept.connect_is(target_name)

            elif keyword == "LIKE":

                concept.connect_like(target_name)

            elif keyword == "LEADS":

                concept.connect_leads(target_name)

            elif keyword == "IS_NOT":

                concept.connect_is_not(target_name)
                # IS_NOT is a correction — cortisol fires to strengthen
                # this neuron's memory that something is NOT true
                concept.activate_cortisol(intensity=3.0)

            elif keyword == "ISA_NOT":

                concept.connect_isa_not(target_name)
                concept.activate_cortisol(intensity=3.0)

            elif keyword == "LIKE_NOT":

                concept.connect_like_not(target_name)
                concept.activate_cortisol(intensity=2.0)

            return

        # -------------------------------------------------------
        # SINGLE CONCEPT: "apple" — just ensure it exists
        # -------------------------------------------------------
        if len(words) == 1:

            self.get(words[0])
            self.touched_this_session.add(words[0])

            return

        # -------------------------------------------------------
        # DEPRECATED PLAIN-LINK FALLTHROUGH
        # Old syntax "apple fruit sweet red" still works for
        # backwards compatibility with legacy training files,
        # but writes to the legacy self.links dict which is no
        # longer used by the typed engines. Logs a warning so
        # migrated files can be identified.
        # -------------------------------------------------------
        concept = words[0]
        parent = self.get(concept)
        parent.activate()
        self.touched_this_session.add(concept)

        for child_name in words[1:]:

            child = self.get(child_name)
            child.activate()
            self.touched_this_session.add(child_name)

            parent.connect(child_name)  # writes to legacy dict

    # ---------------------
    # PHASE 2: INTERNAL LEARNING (CONSOLIDATION / "SLEEP")
    # ---------------------

    def consolidate(self, min_shared=2):
        """
        Runs after external training is complete.

        Scans every cell's is_a_links (typed category relationships)
        and finds categories pointed to by multiple different concepts.
        When a category is shared by `min_shared` or more members,
        the brain builds a REVERSE internal link on that category back
        to each member — without being explicitly taught.

        Example:
            apple  ISA fruit
            banana ISA fruit

            becomes, after consolidation:

            fruit.internal_links = {"apple": 1, "banana": 1}

        Only IS_A links trigger consolidation — IS (property) and LIKE
        (similarity) links do not, since property and similarity hubs
        are not meaningful category organizers in the same way.
        """

        # Step 1: count how many distinct cells point to each ISA target
        incoming = {}

        for cell in self.cells.values():

            for target, weight in cell.is_a_links.items():

                if target not in incoming:

                    incoming[target] = {}

                incoming[target][cell.name] = weight

        # Step 2: for any target shared by >= min_shared parents,
        # create internal reverse links on that target concept
        discoveries = []

        for target_name, sources in incoming.items():

            if len(sources) < min_shared:

                continue

            target_cell = self.get(target_name)

            # hub importance boost: consolidation-discovered categories
            # are structurally important
            target_cell.importance += len(sources) * 0.5

            for source_name, weight in sources.items():

                if source_name in target_cell.is_a_links:

                    continue

                target_cell.connect_internal(source_name, weight)

            discoveries.append((target_name, list(sources.keys())))

        return discoveries

    # ---------------------
    # DISPLAY
    # ---------------------

    def show(self):

        print()
        print("=" * 40)
        print("BRAIN")
        print("=" * 40)

        for cell in self.cells.values():

            cell.show()

    def top_concepts(self, n=20):
        """
        Returns the n most important neurons, sorted highest first.
        Useful once the vocabulary gets large — a full show() of
        hundreds of neurons isn't readable, but "what does the brain
        consider important right now" is.
        """

        ranked = sorted(
            self.cells.values(),
            key=lambda c: c.importance,
            reverse=True,
        )

        return ranked[:n]

    def show_top_concepts(self, n=20):

        print()
        print("=" * 40)
        print(f"TOP {n} MOST IMPORTANT CONCEPTS")
        print("=" * 40)

        for cell in self.top_concepts(n):

            link_count = len(cell.links) + len(cell.internal_links)

            print(
                f"{cell.name:<15} importance={round(cell.importance, 2):<8}"
                f" strength={cell.strength:<6} links={link_count}"
            )

    def summary(self):

        total = len(self.cells)

        isa   = sum(len(c.is_a_links)   for c in self.cells.values())
        is_   = sum(len(c.is_links)      for c in self.cells.values())
        like  = sum(len(c.like_links)    for c in self.cells.values())
        leads = sum(len(c.leads_links)   for c in self.cells.values())
        internal = sum(len(c.internal_links) for c in self.cells.values())

        neg_is   = sum(len(c.is_not_links)   for c in self.cells.values())
        neg_isa  = sum(len(c.isa_not_links)  for c in self.cells.values())
        neg_like = sum(len(c.like_not_links) for c in self.cells.values())

        legacy = sum(len(c.links) for c in self.cells.values())

        typed_total = isa + is_ + like + leads
        neg_total   = neg_is + neg_isa + neg_like

        print()
        print("=" * 40)
        print("BRAIN SUMMARY")
        print("=" * 40)
        print(f"Total neurons          : {total}")
        print(f"Typed links            : {typed_total}")
        print(f"  ISA                  : {isa}")
        print(f"  IS                   : {is_}")
        print(f"  LIKE                 : {like}")
        print(f"  LEADS                : {leads}")
        print(f"Negative links         : {neg_total}")
        print(f"  IS_NOT               : {neg_is}")
        print(f"  ISA_NOT              : {neg_isa}")
        print(f"  LIKE_NOT             : {neg_like}")
        print(f"Consolidation (internal): {internal}")
        if legacy:
            print(f"Legacy links (old data): {legacy}")
        print(f"Total connections      : {typed_total + neg_total + internal}")

    def show_consolidation_report(self, discoveries):

        print()
        print("=" * 40)
        print("INTERNAL CONSOLIDATION REPORT")
        print("=" * 40)

        if not discoveries:

            print("No shared concepts found. Nothing to consolidate.")
            return

        for target_name, sources in discoveries:

            print()
            print(f"Discovered hub: '{target_name}'")
            print(f"  Connected to {len(sources)} concepts -> {sources}")
            print(f"  (no human taught this link directly)")

    # ---------------------
    # PERSISTENCE: WAKE UP / SLEEP
    # ---------------------

    def _path_for(self, name):

        # filenames are file-system safe versions of the concept name
        safe_name = name.lower().strip().replace(" ", "_")

        return os.path.join(self.memory_dir, f"{safe_name}.json")

    def _training_log_path(self):

        # leading underscore so it can never collide with a real
        # concept name (no taught word can produce this filename)
        return os.path.join(self.memory_dir, "_training_log.json")

    def wake_up(self):
        """
        Loads every neuron from the memory folder into RAM.
        Call this once at startup, before any training happens.

        If the memory folder doesn't exist yet, the brain just
        wakes up empty (first run ever) — no error.
        """

        if not os.path.isdir(self.memory_dir):

            print(f"No memory folder found at '{self.memory_dir}/'. Starting fresh.")
            return

        loaded = 0

        for filename in os.listdir(self.memory_dir):

            if not filename.endswith(".json"):

                continue

            if filename == "_training_log.json":

                continue

            filepath = os.path.join(self.memory_dir, filename)

            with open(filepath, "r") as f:

                data = json.load(f)

            cell = Cell.from_dict(data)

            self.cells[cell.name] = cell
            loaded += 1

        print(f"Woke up with {loaded} neuron(s) loaded from '{self.memory_dir}/'.")

        self.experiences.wake_up()

        # load training log, if any
        log_path = self._training_log_path()

        if os.path.isfile(log_path):

            with open(log_path, "r") as f:

                self.training_log = json.load(f)

    def check_training_file(self, filepath):
        """
        Returns True if this exact file content has NOT been applied
        before (safe to proceed), or False if it has (would silently
        re-teach the same facts and double their weights).

        Compares by content hash, not filename — editing a file and
        re-running it is always allowed, since the content is
        genuinely new. Only a byte-for-byte repeat is flagged.
        """

        with open(filepath, "rb") as f:

            content_hash = hashlib.sha256(f.read()).hexdigest()

        filename = os.path.basename(filepath)
        previous_hash = self.training_log.get(filename)

        return previous_hash != content_hash

    def record_training_file(self, filepath):
        """
        Marks a training file as applied, by content hash, so future
        runs can detect an accidental repeat.
        """

        with open(filepath, "rb") as f:

            content_hash = hashlib.sha256(f.read()).hexdigest()

        filename = os.path.basename(filepath)
        self.training_log[filename] = content_hash

    def sleep(self):
        """
        Writes every neuron currently in RAM back to disk, one file
        per neuron. Call this when the program is done training/
        interacting, before it exits.

        Existing files for cells that still exist get overwritten
        (updated weights/links). No neuron is ever lost between runs.

        Before saving, any neuron that was NOT touched this session
        gets a small importance decay (#35 — slow forgetting). It
        never disappears, it just fades a little from disuse.
        """

        os.makedirs(self.memory_dir, exist_ok=True)

        decayed = 0

        for cell in self.cells.values():

            if cell.name not in self.touched_this_session:

                cell.decay()
                decayed += 1

        saved = 0

        for cell in self.cells.values():

            filepath = self._path_for(cell.name)

            with open(filepath, "w") as f:

                json.dump(cell.to_dict(), f, indent=2)

            saved += 1

        # persist the training log so future runs can detect repeats
        log_path = self._training_log_path()

        with open(log_path, "w") as f:

            json.dump(self.training_log, f, indent=2)

        print(f"Brain is asleep. {saved} neuron(s) saved to '{self.memory_dir}/'.")

        if decayed:

            print(f"{decayed} unused neuron(s) decayed slightly (slow forgetting).")

        self.experiences.sleep()
