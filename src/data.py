"""Paths, constants and the modeling table shared by every model."""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

SEED = 2026                       # same seed as the splits (02_splits.ipynb)
IM_SD = 4.635                     # SD of im_2020 over all 50,790 urban AGEBs (IM_SD_NATIONAL in notebook 01)
SAMPLE_FINGERPRINT = "0123c541556c"
TARGET = "im_2020"                # higher = better conditions (README, "Convention for the target")

EMB_MEAN = [f"emb_mean_A{i:02d}" for i in range(64)]
EMB_STD = [f"emb_std_A{i:02d}" for i in range(64)]
EMB_ALL = EMB_MEAN + EMB_STD

SPLIT_COLS = ["fold_random", "fold_spatial", "fold_mun", "fold_city"]


PAIRING_COLS = ["key", "match_type", "im10_aligned", "im10_pct_metro", "iou",
                "census_2010", "census_source", "census_km"]   # census_*: 03_pair_2010.ipynb, section 8.1


def load_table() -> pd.DataFrame:
    """One row per AGEB: dataset (label, geography, embeddings) + frozen splits + 2010 pairing.

    census_2010 is the 2010 census for every AGEB: its own 2010 value, or its neighbors' for AGEBs created after
    2010 (defined in 03_pair_2010.ipynb, section 8.1).
    """
    dataset = pd.read_parquet(PROCESSED / "ageb_dataset_2020.parquet")
    splits = pd.read_csv(PROCESSED / "splits_2020.csv", dtype={"key": str})
    pairing = pd.read_csv(PROCESSED / "ageb_2010_pairing.csv", dtype={"key": str})

    df = (dataset
          .merge(splits[["key", "block_id", *SPLIT_COLS]], on="key", validate="one_to_one")
          .merge(pairing[PAIRING_COLS], on="key", validate="one_to_one"))
    df["has_2010"] = df["im10_aligned"].notna()
    df = df.sort_values("key").reset_index(drop=True)
    assert df["census_2010"].notna().all(), "rerun 03_pair_2010.ipynb: census_2010 is missing"

    fingerprint = hashlib.sha256("\n".join(df["key"]).encode()).hexdigest()[:12]
    assert len(df) == 17_357 and fingerprint == SAMPLE_FINGERPRINT, f"shared AGEB list changed ({fingerprint})"
    assert df[TARGET].notna().all()
    return df
