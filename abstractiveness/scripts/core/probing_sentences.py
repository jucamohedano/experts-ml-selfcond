"""
The probing sentences of each concept, the positives alone or joined into one document, or both sides with their labels.

Used by module 2's text baseline and meaning controls (section 2.3) and by sections 6.2 to 6.4 of module 6.

Explanations: documentation/module_2_similarities.md and documentation/module_6_written_form_units.md.
"""

import functools
import json
import pathlib

import numpy as np


def _cut(text: str, spans: list) -> str:
    """The text with its masked spans removed."""
    for start, end in reversed(spans):
        text = text[:start] + text[end:]
    return text


@functools.lru_cache(maxsize=2)
def load_positive_sentences(dataset_dir: str, concepts: tuple) -> tuple:
    """Each concept's positive sentences, masked spans cut, in the order of concepts, none when its file is missing."""
    root = pathlib.Path(dataset_dir) / "custom"
    sentences = []
    for concept in concepts:
        path = root / f"{concept}.json"
        if not path.exists():
            sentences.append(())
            continue
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        positives = data["sentences"]["positive"]
        spans = data.get("mask_spans", {}).get("positive", [[]] * len(positives))
        sentences.append(tuple(_cut(s, sp) for s, sp in zip(positives, spans)))
    return tuple(sentences)


def load_positive_documents(dataset_dir: str, concepts: tuple) -> tuple:
    """The sentences of load_positive_sentences as one string per concept, empty when its file is missing."""
    return tuple(" ".join(own) for own in load_positive_sentences(dataset_dir, concepts))


def load_labeled_sentences(dataset_dir, concept: str) -> tuple[list, np.ndarray]:
    """A concept's sentences, negatives first as in the pipeline, with their labels."""
    with (pathlib.Path(dataset_dir) / "custom" / f"{concept}.json").open(encoding="utf-8") as handle:
        sides = json.load(handle)["sentences"]
    return sides["negative"] + sides["positive"], np.repeat([0, 1], [len(sides["negative"]), len(sides["positive"])])
