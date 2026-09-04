"""
validate_training_file.py

Validates a training file before running it through trainer.py.
Catches syntax errors that would silently corrupt the brain's data.

Usage:
    python3 validate_training_file.py update_012_training.txt
    python3 validate_training_file.py *.txt

Exit code: 0 if clean, 1 if any errors found.
"""

import sys
import os


TYPED_KEYWORDS = {
    "IS", "ISA", "LIKE", "LEADS",
    "IS_NOT", "ISA_NOT", "LIKE_NOT",
}


def validate_file(filepath):

    if not os.path.isfile(filepath):
        print(f"ERROR: file not found: {filepath}")
        return None

    with open(filepath, "r") as f:
        lines = f.readlines()

    errors = []
    warnings = []

    for i, raw_line in enumerate(lines, 1):

        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        words = line.split()

        # single-word concept — always valid (even if the word is a keyword name)
        if len(words) == 1:
            continue

        # :: experience syntax
        if "::" in line:
            parts = [p.strip() for p in line.split("::")]
            if len(parts) not in (2, 3):
                errors.append(f"  line {i}: bad '::' — expected 2-3 parts, got {len(parts)}: {line!r}")
            elif not all(parts):
                errors.append(f"  line {i}: bad '::' — empty part: {line!r}")
            continue

        # typed keyword in position 1
        if len(words) >= 2 and words[1].upper() in TYPED_KEYWORDS:
            if len(words) != 3:
                errors.append(
                    f"  line {i}: '{words[1].upper()}' requires exactly 3 words "
                    f"(got {len(words)}): {line!r}"
                )
            continue

        # isa/is buried in a longer line
        for j, w in enumerate(words):
            if w.upper() in TYPED_KEYWORDS and j != 1:
                errors.append(
                    f"  line {i}: keyword '{w.upper()}' must be word #2, "
                    f"not word #{j+1}: {line!r}"
                )
                break
            if w.upper() in TYPED_KEYWORDS and j == 1 and len(words) != 3:
                errors.append(
                    f"  line {i}: '{w.upper()}' requires exactly 3 words "
                    f"(got {len(words)}): {line!r}"
                )
                break

        # deprecated plain-link
        if len(words) >= 2 and words[1].upper() not in TYPED_KEYWORDS and "::" not in line:
            if not any(w.upper() in TYPED_KEYWORDS for w in words):
                warnings.append(
                    f"  line {i}: plain-link (deprecated): {line!r}"
                )

    return errors, warnings


def main():

    if len(sys.argv) < 2:
        print("Usage: python3 validate_training_file.py <file> [file2 ...]")
        sys.exit(1)

    any_errors = False

    for filepath in sys.argv[1:]:

        print(f"\nValidating: {filepath}")
        result = validate_file(filepath)

        if result is None:
            any_errors = True
            continue

        errors, warnings = result

        if not errors and not warnings:
            print("  clean — no issues found.")
        else:
            if warnings:
                print(f"  {len(warnings)} warning(s) (deprecated syntax, still trains):")
                for w in warnings[:5]:
                    print(w)
                if len(warnings) > 5:
                    print(f"  ... and {len(warnings) - 5} more")
            if errors:
                print(f"  {len(errors)} ERROR(s) — fix before training:")
                for e in errors:
                    print(e)
                any_errors = True
            else:
                print("  (no blocking errors)")

    sys.exit(1 if any_errors else 0)


if __name__ == "__main__":
    main()
