"""
ask.py

Standalone way to ask the brain "what is X?" and get a multi-hop
is-a inference chain back, without re-running training.

Usage:
    python3 ask.py apple
    python3 ask.py            (then type words interactively)
"""

import sys

from brain import Brain
from inference import show_inference


def main():

    brain = Brain(memory_dir="memory")
    brain.wake_up()

    if not brain.cells:

        print("Brain has no memory yet. Run trainer.py first.")
        return

    if len(sys.argv) > 1:

        concept = " ".join(sys.argv[1:])
        show_inference(brain, concept)
        return

    print()
    print("Ask what something is (or 'quit' to exit).")

    while True:

        concept = input("\nwhat is > ").strip()

        if concept.lower() in ("quit", "exit", "q"):

            break

        if not concept:

            continue

        show_inference(brain, concept)


if __name__ == "__main__":

    main()
