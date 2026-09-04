import uuid


class Cell:

    def __init__(self, name):

        self.id = str(uuid.uuid4())[:8]
        self.name = name.lower()

        # -------------------------------------------------------
        # LEGACY LINKS (kept for disk compatibility, never written
        # by new training. Read-only fallback while vocabulary
        # is being rebuilt with typed syntax.)
        # -------------------------------------------------------
        self.links = {}
        self.internal_links = {}

        # -------------------------------------------------------
        # TYPED RELATIONSHIP LINKS
        # Each has a clear, distinct meaning — no guessing.
        # -------------------------------------------------------

        # ISA: "I am a member of this category"
        # e.g. dog ISA animal
        self.is_a_links = {}

        # IS: "I have this quality or property"
        # e.g. dog IS loyal
        self.is_links = {}

        # LIKE: "I resemble this concept"
        # e.g. dog LIKE wolf
        # Unidirectional — wolf LIKE dog is a separate taught fact.
        self.like_links = {}

        # LEADS: "I am associated with / lead toward this concept"
        # e.g. food LEADS eat, tired LEADS sleep
        # For chains and common-sense reasoning. Replaces the old
        # "needs" workaround and the noisy plain-link chains.
        self.leads_links = {}

        # -------------------------------------------------------
        # NEGATIVE TYPED LINKS (explicit corrections/overrides)
        # These override anything the brain might assume from
        # consolidation or inheritance.
        # -------------------------------------------------------
        self.is_not_links = {}    # fire IS_NOT cold
        self.isa_not_links = {}   # whale ISA_NOT fish
        self.like_not_links = {}  # dog LIKE_NOT cat

        # -------------------------------------------------------
        # CORE NEURON METRICS
        # -------------------------------------------------------
        self.activation = 0
        self.strength = 1
        self.reward = 0
        self.importance = 0.0

        # -------------------------------------------------------
        # ARTIFICIAL HORMONE SYSTEM
        # Simulates emotional weighting of memories. These values
        # modulate how strongly this neuron is remembered and how
        # confidently it's used in reasoning.
        #
        # dopamine  : positive outcome / successful learning boost
        # serotonin : stable confidence from repeated success
        # cortisol  : negative/danger signal — boosts strength
        #             strongly (bad memories stick harder)
        # adrenaline: urgency/significance — temporarily boosts
        #             activation priority for this neuron
        # -------------------------------------------------------
        self.dopamine = 0.0
        self.serotonin = 0.0
        self.cortisol = 0.0
        self.adrenaline = 0.0

        self.parent = None
        self.children = []

    # -----------------------------------------------------------
    # ACTIVATION
    # -----------------------------------------------------------

    def activate(self):

        self.activation += 1
        self.strength += 1
        self.importance += 1.0

        # dopamine fires on normal activation — positive learning
        self.dopamine = min(100.0, self.dopamine + 0.5)

        # repeated activation builds serotonin (stable confidence)
        if self.activation > 3:

            self.serotonin = min(100.0, self.serotonin + 0.2)

    def activate_cortisol(self, intensity=5.0):
        """
        Fired when this neuron is involved in a negative/corrective
        experience (e.g. teaching IS_NOT or ISA_NOT). Bad memories
        strengthen MORE than neutral ones — cortisol boost.
        """

        self.cortisol = min(100.0, self.cortisol + intensity)
        self.strength += int(intensity * 0.5)   # extra strength spike
        self.importance += intensity             # sticks in memory harder

    def activate_adrenaline(self, intensity=3.0):
        """
        Fired for urgent or highly significant events — temporarily
        boosts this neuron's memorability. (Adrenaline decays
        faster than the other hormones during sleep.)
        """

        self.adrenaline = min(100.0, self.adrenaline + intensity)
        self.importance += intensity * 0.5

    def hormone_weighted_importance(self):
        """
        Returns an effective importance score that accounts for
        all hormone levels. Used for ranking and prioritization
        when the brain needs to decide what matters most.
        """

        return (
            self.importance
            + self.dopamine * 0.3
            + self.serotonin * 0.2
            + self.cortisol * 0.5      # cortisol has strongest weight
            + self.adrenaline * 0.4
        )

    def decay(self, rate=0.05, floor=0.1):
        """
        Slow forgetting. Called during sleep for neurons not touched
        this session. Importance fades but never hits zero.
        Adrenaline decays faster than other hormones — it's
        transient by design.
        """

        self.importance = max(floor, self.importance - self.importance * rate)
        self.adrenaline = max(0.0, self.adrenaline - self.adrenaline * 0.3)

        # dopamine and serotonin decay very slowly
        self.dopamine = max(0.0, self.dopamine - self.dopamine * 0.02)
        self.serotonin = max(0.0, self.serotonin - self.serotonin * 0.01)

        # cortisol decays slowly too — bad memories persist
        self.cortisol = max(0.0, self.cortisol - self.cortisol * 0.015)

    # -----------------------------------------------------------
    # TYPED CONNECTION METHODS
    # -----------------------------------------------------------

    def _add_to(self, link_dict, target):

        target = target.lower()
        link_dict[target] = link_dict.get(target, 0) + 1

    def connect(self, other):
        self._add_to(self.links, other)            # legacy

    def connect_internal(self, other, weight=1):
        other = other.lower()
        self.internal_links[other] = self.internal_links.get(other, 0) + weight

    def connect_is_a(self, category):
        self._add_to(self.is_a_links, category)

    def connect_is(self, quality):
        self._add_to(self.is_links, quality)

    def connect_like(self, other):
        self._add_to(self.like_links, other)

    def connect_leads(self, other):
        self._add_to(self.leads_links, other)

    def connect_is_not(self, quality):
        self._add_to(self.is_not_links, quality)

    def connect_isa_not(self, category):
        self._add_to(self.isa_not_links, category)

    def connect_like_not(self, other):
        self._add_to(self.like_not_links, other)

    # -----------------------------------------------------------
    # ALL_LINKS: merged view for activation spreading
    # -----------------------------------------------------------

    def all_links(self):
        """
        Merged view of all positive connections for activation
        spreading. Includes typed links (IS, ISA, LIKE, LEADS)
        since these are genuine conceptual connections. Excludes
        negative links (IS_NOT etc) — those are corrections,
        not associations to spread through.
        Legacy links (self.links, self.internal_links) included
        as fallback during vocabulary migration.
        """

        merged = {}

        for d in (
            self.links,
            self.internal_links,
            self.is_a_links,
            self.is_links,
            self.like_links,
            self.leads_links,
        ):
            for k, v in d.items():
                merged[k] = merged.get(k, 0) + v

        return merged

    # -----------------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------------

    def show(self):

        print()
        print(self.name.upper())
        print("  ID:", self.id)
        print("  Strength:", self.strength)
        print("  Importance:", round(self.importance, 2))
        print("  Hormones: D={:.1f} S={:.1f} C={:.1f} A={:.1f}".format(
            self.dopamine, self.serotonin, self.cortisol, self.adrenaline))
        print("  ISA:", self.is_a_links)
        print("  IS:", self.is_links)
        print("  LIKE:", self.like_links)
        print("  LEADS:", self.leads_links)
        print("  IS_NOT:", self.is_not_links)
        print("  ISA_NOT:", self.isa_not_links)
        print("  LIKE_NOT:", self.like_not_links)
        if self.links:
            print("  [legacy links]:", self.links)

    # -----------------------------------------------------------
    # PERSISTENCE
    # -----------------------------------------------------------

    def to_dict(self):

        return {
            "id": self.id,
            "name": self.name,
            # typed
            "is_a_links": self.is_a_links,
            "is_links": self.is_links,
            "like_links": self.like_links,
            "leads_links": self.leads_links,
            "is_not_links": self.is_not_links,
            "isa_not_links": self.isa_not_links,
            "like_not_links": self.like_not_links,
            # legacy
            "links": self.links,
            "internal_links": self.internal_links,
            # metrics
            "activation": self.activation,
            "strength": self.strength,
            "reward": self.reward,
            "importance": self.importance,
            # hormones
            "dopamine": self.dopamine,
            "serotonin": self.serotonin,
            "cortisol": self.cortisol,
            "adrenaline": self.adrenaline,
        }

    @classmethod
    def from_dict(cls, data):

        cell = cls(data["name"])

        cell.id = data.get("id", cell.id)

        # typed links
        cell.is_a_links = data.get("is_a_links", {})
        cell.is_links = data.get("is_links", {})
        cell.like_links = data.get("like_links", {})
        cell.leads_links = data.get("leads_links", {})
        cell.is_not_links = data.get("is_not_links", {})
        cell.isa_not_links = data.get("isa_not_links", {})
        cell.like_not_links = data.get("like_not_links", {})

        # legacy (read-only, not written by new training)
        cell.links = data.get("links", {})
        cell.internal_links = data.get("internal_links", {})

        # metrics
        cell.activation = data.get("activation", 0)
        cell.strength = data.get("strength", 1)
        cell.reward = data.get("reward", 0)
        cell.importance = data.get("importance", 0.0)

        # hormones
        cell.dopamine = data.get("dopamine", 0.0)
        cell.serotonin = data.get("serotonin", 0.0)
        cell.cortisol = data.get("cortisol", 0.0)
        cell.adrenaline = data.get("adrenaline", 0.0)

        return cell
