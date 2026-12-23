# GrowingBrain — Experimental Knowledge Graph

[Tagged release: v0.1-prototype](https://github.com/anchit77702/neural-ai/releases/tag/v0.1-prototype) — Download the verified research prototype source.

A Python prototype that learns concepts and explicit relationships from text, stores them locally, and explores how graph-based reasoning can produce explanations.

**Status:** Research prototype, not a production LLM or a general-purpose assistant.

## Features

- Learn typed relationships (`ISA`, `IS`, `LIKE`, `LEADS`) and negations.
- Follow multi-hop category chains and inherited properties.
- Spread activation across related concepts and explain associations.
- Use an interactive conversation session that loads relevant concepts from disk as needed.
- Build an interactive HTML visualization of the learned network.

## Quick start

Install Python 3 and Git. The core Python modules use the standard library.

```bash
git clone https://github.com/anchit77702/neural-ai.git
cd neural-ai
python validate_training_file.py training.txt
python trainer.py
python ask.py apple
python talk2.py
```

The trainer writes generated state to the local `memory/` folder and regenerates `brain_graph.html`. In conversation mode, try `what is a dog`, `more` or `?`; type `quit` to exit. **Verified on Python 3.10.11:** validation, training, inference and interactive launch all exited successfully using a fresh checkout and the bundled sample data. Training generated a graph of 274 nodes and 258 edges, with 30 experience records. For example, `python ask.py apple` returned `apple is a kind of thing. apple IS: red, sweet, round.`

## Architecture

| Component | Purpose |
|---|---|
| `brain.py`, `cell.py`, `experience.py` | Persistent concepts, links and experiences |
| `trainer.py`, `validate_training_file.py` | Training and input validation |
| `activation.py`, `inference.py`, `common_sense.py` | Graph activation, inference and association |
| `sentence.py`, `converse.py`, `talk2.py` | Descriptions and multi-turn conversation |
| `read.py`, `text_ingest.py` | Experimental prose ingestion |
| `visualize_brain.py` | Graph visualization |

## Visual demo

![Selected sample graph concepts and relationships](docs/knowledge-graph-example.svg)

This static diagram shows selected actual edges from the bundled graph, including its category chain and experience relationships.

The repository includes [an example HTML graph](brain_graph.html). After training, open the regenerated graph in a browser to inspect learned nodes and connections.

## Limitations

Reasoning depends on supplied knowledge and supported relationship patterns. Text ingestion is heuristic; it can misunderstand prose. Keep private training material and generated memory out of version control. Review responses instead of treating them as verified facts.
