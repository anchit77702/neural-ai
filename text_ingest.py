"""
text_ingest.py

Bulk-Text Ingestion.

Lets you paste a whole paragraph or article instead of writing one
training line at a time. This does NOT change how the brain learns
— it's a translator that turns raw prose into the exact same
"subject word1 word2..." line format training.txt has always used,
then feeds those lines through Brain.learn() exactly like any other
training file.

Why not just split on spaces and use the first word as parent?
Because real prose is full of function words ("the", "a", "is",
"of"...). Naively treating "the" as the subject of half the
sentences in a paragraph would make "the" a giant, meaningless hub
connected to everything — exactly the failure mode flagged when
this feature was first discussed.

How it actually works:
  1. Split the passage into sentences (on . ! ?).
  2. Tokenize each sentence into lowercase words, stripping
     punctuation.
  3. Filter out stopwords (function words: articles, pronouns,
     prepositions, conjunctions, common verbs-to-be) — these are
     already taught as their own tagged concepts elsewhere; they're
     just not useful as the BACKBONE of a content link.
  4. The first remaining content word becomes the subject; the rest
     become its linked words, in the existing space-separated format.
  5. If a sentence reduces to exactly 2 or 3 content words and the
     second one is a known verb, Brain.learn() will automatically
     route it to Experience storage (#32) — no special handling
     needed here, that logic already exists.

This is intentionally simple — no part-of-speech tagging, no real
grammar parsing. It's a heuristic that produces reasonable training
lines from real text, not a guarantee of correct linguistic analysis.
"""

import re


# Function words filtered out before forming links. Deliberately a
# fixed list rather than relying on the brain's own article/pronoun/
# preposition tags, since ingestion needs to work even on a freshly
# wiped brain that hasn't been taught those tags yet.
STOPWORDS = {
    "a", "an", "the",
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "is", "are", "was", "were", "be", "been", "being",
    "am", "do", "does", "did", "doing",
    "has", "have", "had", "having",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "of", "off", "over", "under", "again",
    "and", "but", "or", "nor", "so", "yet", "because", "if", "as",
    "this", "that", "these", "those",
    "there", "here", "when", "where", "why", "how",
    "not", "no", "than", "then", "too", "very", "just", "also",
}


def split_sentences(text):
    """
    Splits a passage into sentences on . ! ? — simple boundary
    detection, not a full sentence parser.
    """

    raw_sentences = re.split(r"[.!?]+", text)

    return [s.strip() for s in raw_sentences if s.strip()]


# clause-joining conjunctions that, left inside one line, would
# incorrectly merge two unrelated ideas under one subject — e.g.
# "birds flew over the river while the sun shined" would otherwise
# link "birds" to "sun" and "shined", which isn't a real relationship.
#
# Deliberately NOT splitting on "and"/"but"/"or"/"so": those just as
# often join a compound subject ("the cat and the dog played") or a
# compound property list ("the apple is red and sweet") as they join
# two genuinely separate clauses. Splitting on them would silently
# drop real words from short, common sentences more often than it
# fixes long ones — a worse tradeoff than leaving an occasional
# compound sentence merged under one subject.
CLAUSE_SPLITTERS = re.compile(
    r"\b(while|because|although|though|since|when|if)\b"
)


def split_clauses(sentence):
    """
    Further splits a sentence on clause-joining conjunctions, so each
    clause gets its own training line with its own subject, instead
    of one clause's words leaking into another's.
    """

    parts = CLAUSE_SPLITTERS.split(sentence)

    # re.split with a capturing group returns the splitter words too
    # interleaved with the text — keep only the actual text chunks
    clauses = [parts[i] for i in range(0, len(parts), 2)]

    return [c.strip() for c in clauses if c.strip()]


def tokenize(sentence):
    """
    Lowercases and strips punctuation, returning a clean word list.
    """

    words = re.findall(r"[a-zA-Z']+", sentence.lower())

    return [w.strip("'") for w in words if w.strip("'")]


def content_words(words):
    """
    Removes stopwords, keeping only words likely to carry real
    meaning for the graph.
    """

    return [w for w in words if w not in STOPWORDS]


def sentence_to_training_line(sentence):
    """
    Converts one sentence into a training line in the existing
    "subject word1 word2..." format, or None if the sentence has
    fewer than 2 usable content words (nothing meaningful to link).
    """

    words = tokenize(sentence)
    content = content_words(words)

    if len(content) < 2:

        return None

    subject = content[0]
    rest = content[1:]

    # cap line length so one long run-on sentence doesn't create an
    # unrealistically huge fan-out from a single subject
    rest = rest[:6]

    return subject + " " + " ".join(rest)


def passage_to_training_lines(text):
    """
    Converts a full passage into a list of training lines, one per
    usable clause. This is the main entry point — the result can
    be fed directly into Brain.learn() line by line, or written out
    as a training file for inspection before running.
    """

    sentences = split_sentences(text)

    lines = []

    for sentence in sentences:

        for clause in split_clauses(sentence):

            line = sentence_to_training_line(clause)

            if line:

                lines.append(line)

    return lines


def ingest(brain, text, source_label="pasted text"):
    """
    Converts a passage to training lines and feeds them through the
    brain's existing learn() pipeline. Returns a summary dict so the
    caller can report what happened.
    """

    lines = passage_to_training_lines(text)

    before_count = len(brain.cells)
    before_experience_count = len(brain.experiences.experiences)

    for line in lines:

        brain.learn(line)

    after_count = len(brain.cells)
    after_experience_count = len(brain.experiences.experiences)

    return {
        "source": source_label,
        "sentences_processed": len(lines),
        "lines": lines,
        "new_neurons": after_count - before_count,
        "new_experiences": after_experience_count - before_experience_count,
        "total_neurons": after_count,
    }


def show_ingest_report(result):

    print()
    print("=" * 40)
    print(f"BULK TEXT INGESTION: {result['source']}")
    print("=" * 40)
    print(f"Sentences processed : {result['sentences_processed']}")
    print(f"New neurons created : {result['new_neurons']}")
    print(f"New experiences     : {result['new_experiences']}")
    print(f"Total neurons now   : {result['total_neurons']}")

    if result["lines"]:

        print()
        print("Sample of converted training lines:")

        for line in result["lines"][:8]:

            print(f"  {line}")

        if len(result["lines"]) > 8:

            print(f"  ... and {len(result['lines']) - 8} more")
