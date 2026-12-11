"""Dataset for the UK Biobank PPG age workflow."""

import numpy as np
from torch.utils.data import Dataset

from .utils import normalize_ppg, parse_ppg


class PPGAgeDB(Dataset):
    """Wrap a data frame containing participant IDs, serialized PPG, and ages.

    The caller supplies the cohort or split. Samples are returned as
    ``(participant_id, ppg, age)``, with PPG shaped ``(1, length)``.
    """

    def __init__(
        self,
        df,
        split="train",
        *,
        id_column="eid",
        ppg_column="PPG",
        age_column="Age",
    ):
        self.df = df
        self.split = split
        self.id_column = id_column
        self.ppg_column = ppg_column
        self.age_column = age_column

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        eid = row[self.id_column]
        signal = normalize_ppg(parse_ppg(row[self.ppg_column]))
        age = np.asarray(row[self.age_column], dtype=np.float32)
        return eid, np.expand_dims(signal, axis=0), age
