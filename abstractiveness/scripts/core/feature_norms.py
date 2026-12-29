"""
The features that people list for the concept words, from the norms of Buchanan, Valentine and Maxwell (2019).

Used by section 2.3 of module 2 as a control for the agreement of the expert sets with the human ratings.

Explanations: documentation/dataset_and_metadata.md, section 15.
"""

import logging
import pathlib

import pandas as pd

from core.data_preparation.frequency_covariates import ASSETS_DIR, inflected_forms

log = logging.getLogger(__name__)

NORMS_PATH = ASSETS_DIR / "feature_norms" / "buchanan2019_final_words_2017.csv"
FEATURE_COLUMNS = ["concept", "feature", "weight"]
# Their entry describes another sense: a calendar day, the verb, a fighter, and the vegetable.
WRONG_SENSE = frozenset({"date", "swallow", "boxers", "squash__sports"})


def load_feature_norms(word_of: dict, path: pathlib.Path = NORMS_PATH) -> pd.DataFrame:
    """One row per concept and feature stem, the weight being its mentions per 100 participants of the cue, over
    every source, forms of one stem counted together. A concept without its own cue takes that of its singular or
    plural.
    """
    if not path.exists():
        log.warning(f"{path} is missing, feature norms skipped")
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    rows = pd.read_csv(path, encoding="latin1", keep_default_na=False)
    listed = rows.groupby(["cue", "translated"])["frequency_feature"].sum()
    participants = rows.groupby(["cue", "where"])["n"].max().groupby("cue").sum()
    frames = []
    for concept, word in word_of.items():
        cue = next((form for form in [word, *sorted(inflected_forms(word))] if form in participants.index), None)
        if cue is None or concept in WRONG_SENSE:
            continue
        weight = 100 * listed[cue] / participants[cue]
        frames.append(pd.DataFrame({"concept": concept, "feature": weight.index, "weight": weight.to_numpy()}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FEATURE_COLUMNS)
