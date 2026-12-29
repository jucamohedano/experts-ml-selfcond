"""
Similarities of two concepts that do not come from the model: the TF-IDF cosine of their positive probing sentences, the
overlap of the features people list for them, and the similarity a sentence encoder gives to their sentences.

Used by module 2's text baseline and meaning controls (section 2.3) and module 5's text cells and controls.

Explanations: documentation/module_2_similarities.md, section 2.3.
"""

import functools

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from core.probing_sentences import load_positive_documents


@functools.lru_cache(maxsize=2)
def text_similarity_matrix(dataset_dir: str, concepts: tuple) -> np.ndarray:
    """Cosine between the TF-IDF vectors of every two concepts' positive sentences, NaN for a concept without sentences."""
    documents = load_positive_documents(dataset_dir, concepts)
    vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(documents)
    similarity = (vectors @ vectors.T).toarray()
    missing = np.array([not document for document in documents])
    similarity[missing, :] = np.nan
    similarity[:, missing] = np.nan
    return similarity


def text_similarity_frame(dataset_dir, concepts: list) -> pd.DataFrame | None:
    """text_similarity_matrix as a square frame labelled by concept, None without a dataset folder."""
    if dataset_dir is None:
        return None
    concepts = list(concepts)
    return pd.DataFrame(text_similarity_matrix(str(dataset_dir), tuple(concepts)), index=concepts, columns=concepts)


def feature_overlap_matrix(norms: pd.DataFrame, concepts: list) -> np.ndarray:
    """Cosine between the feature weights of every two concepts (the frame of load_feature_norms), NaN without norms."""
    weights = (
        norms.pivot(index="concept", columns="feature", values="weight").reindex(list(concepts)).to_numpy(dtype=float)
    )
    missing = np.isnan(weights).all(axis=1)
    weights = np.nan_to_num(weights)
    length = np.linalg.norm(weights, axis=1)
    unit = weights / np.where(length > 0, length, 1)[:, None]
    overlap = unit @ unit.T
    overlap[missing, :] = np.nan
    overlap[:, missing] = np.nan
    return overlap


def embedding_similarity_matrix(sentences: list, model_dir, batch_size: int = 64) -> np.ndarray:
    """Cosine between every two concepts' mean sentence embedding, NaN for a concept without sentences. A sentence
    embedding is the mean of the encoder's last hidden states over the tokens of the sentence, scaled to length 1."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    owner = np.repeat(np.arange(len(sentences)), [len(own) for own in sentences])
    texts = [text for own in sentences for text in own]
    totals = np.zeros((len(sentences), model.config.hidden_size))
    order = np.argsort([len(text) for text in texts], kind="stable")
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            tokens = tokenizer([texts[i] for i in batch], padding=True, truncation=True, return_tensors="pt")
            mask = tokens["attention_mask"].unsqueeze(-1)
            states = (model(**tokens).last_hidden_state * mask).sum(1) / mask.sum(1)
            np.add.at(totals, owner[batch], torch.nn.functional.normalize(states, dim=1).numpy())
    length = np.linalg.norm(totals, axis=1)
    unit = totals / np.where(length > 0, length, np.nan)[:, None]
    return unit @ unit.T
