"""
The sentence-embedding control: what the Jaccard index still tells about the ratings once an encoder's reading of the
same masked sentences is partialled out.

Checks, with a tiny BERT of random weights instead of the real encoder:
  1. A concept vector is the mean over its sentences of the length-normalized mean of the token states, computed by
     hand, so a sentence gives the same vector alone and beside longer ones. Identical sentences give similarity 1, a
     concept without sentences NaN.
  2. The sentences read are the masked ones, without the concept word, and load_positive_documents joins the same
     sentences.
  3. When the Jaccard index and the ratings share only a common cause e, their correlation is clear and their partial
     given e is about 0. The partial given an e equal to the Jaccard index is undefined and comes back as NaN.
  4. The stored matrix is read in the order asked for, NaN for an unknown concept, and a missing file gives None.

Usage, from scripts/:
    python tests/check_module2_embedding_control.py
"""

import json
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core.data_preparation.build_context_only_dataset import OUTPUT_DIR
from core.human_similarity_ratings import load_human_similarity
from core.probing_sentences import load_positive_documents, load_positive_sentences
from core.sentence_embeddings import load_embedding_similarity
from modules.module_2_similarities import WEIGHTED_MEAN, meaning_control_table
from modules.shared_text_measures import embedding_similarity_matrix
from _report import run

WORDS = "the a red apple grows on tree fast cars need engines and highways".split()


def tiny_encoder(folder: pathlib.Path) -> None:
    """A two-layer BERT of random weights over the words of the toy sentences."""
    (folder / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=5 + len(WORDS), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32
    )
    BertModel(config).save_pretrained(folder)
    BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)


def checks(failures: list) -> str:
    short, long = "the red apple", "the red apple grows on a tree and the fast cars need highways and engines"
    with tempfile.TemporaryDirectory() as root:
        folder = pathlib.Path(root)
        tiny_encoder(folder)
        similarity = embedding_similarity_matrix(
            [[short, long], [short, long], [short], ["fast cars need engines"], []], folder
        )
        tokenizer, model = AutoTokenizer.from_pretrained(folder), AutoModel.from_pretrained(folder).eval()
        with torch.no_grad():
            states = [
                model(**tokenizer(text, return_tensors="pt")).last_hidden_state[0].mean(0).numpy()
                for text in (short, long)
            ]
        stored = folder / "similarity.csv"
        pd.DataFrame(similarity[:2, :2], index=["b", "a"], columns=["b", "a"]).to_csv(stored)
        read = load_embedding_similarity(["a", "zz", "b"], stored)
        if load_embedding_similarity(["a"], folder / "none.csv") is not None:
            failures.append("a missing file does not give None")
    vectors = [state / np.linalg.norm(state) for state in states]
    both = (vectors[0] + vectors[1]) / 2
    if abs(similarity[0, 2] - both @ vectors[0] / np.linalg.norm(both)) > 1e-5 or abs(similarity[0, 1] - 1) > 1e-6:
        failures.append(
            f"similarity {similarity[0, 2]:.6f} against {both @ vectors[0] / np.linalg.norm(both):.6f} by hand"
        )
    if (
        similarity[0, 3] > 0.999
        or not np.isnan(similarity[4]).all()
        or not np.allclose(similarity[:4, :4], similarity[:4, :4].T)
    ):
        failures.append(f"different sentences {similarity[0, 3]:.4f}, or a concept without sentences is not NaN")
    if read.shape != (3, 3) or abs(read[0, 2] - 1) > 1e-6 or not np.isnan(read[1]).all():
        failures.append(f"stored matrix read as {read}")

    sentences = load_positive_sentences(str(OUTPUT_DIR), ("bed", "tuxedo"))
    if [len(own) for own in sentences] != [400, 400] or any(
        " bed " in text or "tuxedo" in text.lower() for own in sentences for text in own
    ):
        failures.append("the sentences are not the masked ones")
    if load_positive_documents(str(OUTPUT_DIR), ("bed", "tuxedo")) != tuple(" ".join(own) for own in sentences):
        failures.append("the documents are not the joined sentences")

    rng = np.random.default_rng(4)
    pairs = load_human_similarity()
    concepts = sorted({*pairs["concept_a"], *pairs["concept_b"]})
    a, b = (pd.Index(concepts).get_indexer(pairs[side]) for side in ("concept_a", "concept_b"))
    cause, jaccard, text = (np.zeros((len(concepts), len(concepts))) for _ in range(3))
    rating = pairs["mean_rating"].to_numpy()
    cause[a, b] = rating
    jaccard[a, b] = rating + rng.normal(0, 1, len(pairs))
    text[a, b] = rng.normal(0, 1, len(pairs))
    noisy = pairs.assign(mean_rating=rating + rng.normal(0, 1, len(pairs)))
    import modules.module_2_similarities as module
    original, module.load_human_similarity = module.load_human_similarity, lambda: noisy
    try:
        table = meaning_control_table(
            concepts, jaccard, text, {"embedding": cause, "itself": jaccard}, None, n_draws=199
        )
    finally:
        module.load_human_similarity = original
    pick = lambda control, given: table[
        (table["control"] == control)
        & (table["x"] == "jaccard")
        & (table["y"] == "human")
        & (table["controls"] == given)
        & (table["category"] == WEIGHTED_MEAN)
    ].iloc[0]
    raw, partial, itself = pick("embedding", "none"), pick("embedding", "embedding"), pick("itself", "itself")
    if raw["rho"] < 0.2 or abs(partial["rho"]) > 0.06 or partial["p"] < 0.01:
        failures.append(f"common cause: {raw['rho']:.3f} falls to {partial['rho']:.3f}, p {partial['p']:.3f}")
    if np.isfinite(itself["rho"]) or np.isfinite(itself["p"]):
        failures.append(f"the partial given the Jaccard index itself is {itself['rho']}")
    return (f"pooling by hand, masked sentences, a common cause takes {raw['rho']:.2f} to {partial['rho']:.2f}, "
            "J given J undefined")


if __name__ == "__main__":
    sys.exit(run(__file__, checks))
