"""
talk2.py

The fuller conversation interface, using the new Session-based
engine from converse.py. This replaces talk.py for interactive use
(talk.py is kept for trainer.py demos and backwards compatibility).

Key differences from talk.py:
  - Lazy neuron loading: starts with ~35 neurons in RAM, grows
    as the conversation develops. Full brain stays on disk.
  - Multi-turn context: "?" and "more" follow-ups work correctly.
  - RAM usage display: shows how many neurons are loaded each turn,
    so you can watch the brain wake up concept by concept.

Usage:
    python3 talk2.py
"""

import sys

from converse import Session

EXIT_WORDS = {"quit", "exit", "q", "bye", "goodbye"}


def main():

    print()
    print("GrowingBrain — Conversation Mode")
    print("Lazy loading: only relevant neurons wake up per question.")
    print("Follow-ups: type '?' for why, 'more' for more on current topic.")
    print("Type 'quit' to exit.")
    print()

    session = Session(memory_dir="memory")

    print(f"[Started: {session.ram_summary()}]")
    print()

    while True:

        try:

            user_input = input("you> ").strip()

        except (EOFError, KeyboardInterrupt):

            print("\nbrain> Going back to sleep.")
            break

        if not user_input:

            continue

        if user_input.lower() in EXIT_WORDS:

            print("brain> Going back to sleep.")
            break

        response = session.turn(user_input)

        print(f"brain> {response}")
        print(f"       [{session.ram_summary()}]")
        print()


if __name__ == "__main__":

    main()
