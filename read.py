"""
read.py

Paste a paragraph or article and the brain learns from it directly,
without writing training-file lines by hand.

Usage:
    python3 read.py
    (then paste your text, finish with a blank line or Ctrl+D)

    python3 read.py somefile.txt
    (reads and ingests an entire text file)

This wakes up the brain, ingests the text, shows a report, and puts
the brain back to sleep — same lifecycle as trainer.py.
"""

import sys

from brain import Brain
from text_ingest import ingest, show_ingest_report
import visualize_brain


def read_pasted_text():

    print("Paste your text below. Finish with an empty line (press Enter twice):")
    print()

    lines = []

    while True:

        try:

            line = input()

        except EOFError:

            break

        if line == "" and lines and lines[-1] == "":

            break

        lines.append(line)

    return "\n".join(lines).strip()


def main():

    brain = Brain(memory_dir="memory")
    brain.wake_up()

    if len(sys.argv) > 1:

        filepath = sys.argv[1]

        with open(filepath, "r") as f:

            text = f.read()

        source_label = filepath

    else:

        text = read_pasted_text()
        source_label = "pasted text"

    if not text.strip():

        print("No text provided.")
        return

    result = ingest(brain, text, source_label=source_label)
    show_ingest_report(result)

    brain.sleep()

    visualize_brain.main()


if __name__ == "__main__":

    main()
