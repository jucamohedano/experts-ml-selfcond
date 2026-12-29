"""
The similarity of the concepts' masked probing sentences according to a small sentence encoder, stored once and read by
section 2.3 of module 2 as a control.

The encoder is a public model saved in a local folder. It never sees the concept words, which are cut from the
sentences.

Usage, from scripts/ (CPU, some minutes, nothing is downloaded):
    python -m core.sentence_embeddings <model folder>

Explanations: documentation/module_2_similarities.md, section 2.3.
"""

import argparse
import json
import logging
import pathlib

import numpy as np
import pandas as pd

from core.data_preparation.build_context_only_dataset import OUTPUT_DIR
from core.data_preparation.frequency_covariates import ASSETS_DIR
from core.probing_sentences import load_positive_sentences

log = logging.getLogger(__name__)

SIMILARITY_PATH = ASSETS_DIR / "sentence_embedding_similarity_v3_context_only.csv"


def load_embedding_similarity(concepts: list, path: pathlib.Path = SIMILARITY_PATH) -> np.ndarray | None:
    """The stored similarity in the order of concepts, NaN for a concept it lacks, None with one log line when
    missing."""
    if not path.exists():
        log.info(
            f"  {path.name} is missing, the sentence-embedding control is skipped (python -m core.sentence_embeddings)"
        )
        return None
    return pd.read_csv(path, index_col=0).reindex(index=list(concepts), columns=list(concepts)).to_numpy()


def main() -> None:
    """Encode the masked positives of every concept and store the similarity of every two concepts."""
    from modules.shared_text_measures import embedding_similarity_matrix
    parser = argparse.ArgumentParser(description="Store the encoder's similarity of the masked probing sentences.")
    parser.add_argument("model_dir", type=pathlib.Path)
    model_dir = parser.parse_args().model_dir
    concepts = sorted(path.stem for path in (OUTPUT_DIR / "custom").glob("*.json"))
    similarity = embedding_similarity_matrix(load_positive_sentences(str(OUTPUT_DIR), tuple(concepts)), model_dir)
    pd.DataFrame(similarity, index=concepts, columns=concepts).to_csv(SIMILARITY_PATH)
    SIMILARITY_PATH.with_suffix(".json").write_text(json.dumps(
        {"model": model_dir.name, "sentences": OUTPUT_DIR.name, "concepts": len(concepts)}, indent=1))
    print(f"wrote {SIMILARITY_PATH}: {len(concepts)} concepts")


if __name__ == "__main__":
    main()
