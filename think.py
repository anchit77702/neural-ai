"""
think.py

Standalone way to "ask" the trained brain about a concept and watch
activation spread through its graph, without re-running training.

Usage:
    python3 think.py apple
    python3 think.py            (then type words interactively)
"""

import sys

from brain import Brain
from activation import show_spread


def main():

    brain = Brain(memory_dir="memory")
    brain.wake_up()

    if not brain.cells:

        print("Brain has no memory yet. Run trainer.py first.")
        return

    if len(sys.argv) > 1:

        seed = " ".join(sys.argv[1:])
        show_spread(brain, seed)
        return

    print()
    print("Type a concept to activate (or 'quit' to exit).")

    while True:

        seed = input("\n> ").strip()

        if seed.lower() in ("quit", "exit", "q"):

            break

        if not seed:

            continue

        show_spread(brain, seed)


if __name__ == "__main__":

    main()
