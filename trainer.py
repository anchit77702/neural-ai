import sys

from brain import Brain
from activation import show_spread
from inference import show_inference
from sentence import show_sentence
from talk import respond
from common_sense import show_why_related
from converse import Session
import visualize_brain


brain = Brain(memory_dir="memory")

# defaults to training.txt, but accepts any file so update rollouts
# can be run as: python3 trainer.py update_002_training.txt
# pass --force as a second argument to deliberately re-apply a file
# that was already trained (e.g. for intentional reinforcement)
args = [a for a in sys.argv[1:] if a != "--force"]
force = "--force" in sys.argv[1:]

training_file = args[0] if args else "training.txt"


# ============================================================
# PHASE 0: WAKE UP (load existing neurons from disk, if any)
# ============================================================

print("=" * 40)
print("PHASE 0: WAKING UP")
print("=" * 40)

brain.wake_up()


# ============================================================
# SAFETY CHECK: has this exact file already been applied?
# Prevents accidentally re-running a training file and silently
# doubling every fact's weight. Pass --force to do it on purpose.
# ============================================================

if not brain.check_training_file(training_file):

    if not force:

        print()
        print("=" * 40)
        print("STOPPED: DUPLICATE TRAINING FILE DETECTED")
        print("=" * 40)
        print(f"'{training_file}' has already been applied — its content")
        print("is byte-for-byte identical to a previous run. Re-running it")
        print("would silently double every fact's weight.")
        print()
        print("If you genuinely want to re-teach this file on purpose")
        print(f"(intentional reinforcement), run again with --force:")
        print(f"  python3 trainer.py {training_file} --force")
        sys.exit(1)

    else:

        print()
        print(f"NOTE: '{training_file}' was already applied before, but")
        print("--force was passed, so it will be re-taught on purpose.")


# ============================================================
# PHASE 1: EXTERNAL LEARNING (taught directly from training.txt)
# ============================================================

print()
print("=" * 40)
print("PHASE 1: EXTERNAL LEARNING")
print("=" * 40)
print(f"Training file: {training_file}")

lines_learned = 0

with open(training_file, "r") as file:

    for line in file:

        line = line.strip()

        if line == "" or line.startswith("#"):

            continue

        brain.learn(line)
        lines_learned += 1

print(f"External training complete. {lines_learned} line(s) processed.")


# ============================================================
# PHASE 2: INTERNAL LEARNING (consolidation / "sleep" scan)
# ============================================================

print()
print("=" * 40)
print("PHASE 2: INTERNAL CONSOLIDATION")
print("=" * 40)
print("Brain is scanning itself for shared concepts...")

discoveries = brain.consolidate(min_shared=2)

brain.show_consolidation_report(discoveries)


# ============================================================
# FINAL STATE OF THE BRAIN (summary, not a full dump)
# ============================================================

print()
print("Training + Consolidation Complete.")

brain.summary()
brain.show_top_concepts(25)


# ============================================================
# PHASE 2.5: ACTIVATION ENGINE DEMO
# Spreads activation from a couple of seed concepts to show the
# brain "thinking" — this is read-only, it doesn't change memory.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.5: ACTIVATION SPREAD DEMO")
print("=" * 40)

demo_seeds = ["apple", "dog", "noun"]

for seed in demo_seeds:

    if seed in brain.cells:

        show_spread(brain, seed, top_n=8)


# ============================================================
# PHASE 2.6: MULTI-HOP INFERENCE DEMO
# Walks typed is-a chains, if any exist yet. Read-only.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.6: MULTI-HOP INFERENCE DEMO")
print("=" * 40)

inference_seeds = ["apple", "dog", "pen", "teacher"]

for seed in inference_seeds:

    if seed in brain.cells:

        show_inference(brain, seed)


# ============================================================
# PHASE 2.7: SENTENCE CONSTRUCTION DEMO
# Generates descriptive sentences from real graph data. Read-only.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.7: SENTENCE CONSTRUCTION DEMO")
print("=" * 40)

sentence_seeds = ["apple", "banana", "dog", "cat", "sun", "tree", "lion"]

for seed in sentence_seeds:

    if seed in brain.cells:

        show_sentence(brain, seed)


# ============================================================
# PHASE 2.8: CONVERSATION ENGINE DEMO
# Routes a few sample lines through talk.py's respond(), showing
# the combined engines answering in one voice. Read-only.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.8: CONVERSATION ENGINE DEMO")
print("=" * 40)

conversation_demo_lines = [
    "what is a whale",
    "tell me about bee",
    "castle",
    "what is xyzunknown",
]

for line in conversation_demo_lines:

    print()
    print(f"  you> {line}")
    print(f"  brain> {respond(brain, line)}")


# ============================================================
# PHASE 2.9: EXPERIENCE-BASED LEARNING DEMO (#32)
# Shows events stored separately from properties. Read-only.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.9: EXPERIENCE-BASED LEARNING DEMO")
print("=" * 40)
print(f"Total experiences recorded: {len(brain.experiences.experiences)}")

experience_demo_lines = [
    "what has dog done",
    "what does cat do",
    "what has lion done",
    "what has owl done",
    "what has spider done",
    "what has bear done",
]

for line in experience_demo_lines:

    print()
    print(f"  you> {line}")
    print(f"  brain> {respond(brain, line)}")


# ============================================================
# PHASE 2.10: COMMON SENSE DEMO (#39)
# Narrated activation paths, always hedged by confidence. Read-only.
# This is association the brain has noticed, NOT verified fact —
# see common_sense.py for why that distinction matters.
# ============================================================

print()
print("=" * 40)
print("PHASE 2.10: COMMON SENSE DEMO")
print("=" * 40)

common_sense_demo_lines = [
    "why is food related to alive",
    "why is apple related to noun",
    "why is dog related to car",
]

for line in common_sense_demo_lines:

    print()
    print(f"  you> {line}")
    print(f"  brain> {respond(brain, line)}")

show_why_related(brain, "food", top_n=3)


# ============================================================
# PHASE 3: SLEEP (persist every neuron back to disk)
# ============================================================

print()
print("=" * 40)
print("PHASE 3: GOING TO SLEEP")
print("=" * 40)

brain.record_training_file(training_file)
brain.sleep()


# ============================================================
# PHASE 3.5: CONVERSATION ENGINE DEMO (#40)
# Runs AFTER sleep so newly-taught neurons are on disk and
# accessible to the Session's lazy loader. A fresh Session
# starts with only the always-awake set and grows per turn.
# ============================================================

print()
print("=" * 40)
print("PHASE 3.5: CONVERSATION ENGINE DEMO")
print("=" * 40)

session = Session(memory_dir="memory")
print(f"Session started: {session.ram_summary()}")

converse_demo = [
    "tell me about dolphin",
    "?",
    "more",
    "what is shark",
    "why is shark related to food",
    "what has astronaut done",
]

for line in converse_demo:

    print()
    print(f"  you> {line}")
    print(f"  brain> {session.turn(line)}")
    print(f"  [{session.ram_summary()}]")


# ============================================================
# PHASE 4: AUTO-REGENERATE VISUALIZATION
# Every training run rebuilds brain_graph.html from the CURRENT
# memory/ folder, so the visualizer can never go stale — you
# never have to remember a separate step.
# ============================================================

print()
print("=" * 40)
print("PHASE 4: REGENERATING VISUALIZATION")
print("=" * 40)

# calls the same main() used when running visualize_brain.py directly
# (and the same one read.py calls) — single source of truth, so this
# can't drift out of sync with experience-edge handling or any other
# future change to how the graph is built.
visualize_brain.main()
