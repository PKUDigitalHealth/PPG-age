"""Waveform parsing and normalization for cohort data."""

import numpy as np


def parse_ppg(raw_ppg: str) -> np.ndarray:
    """Read samples from the pipe-terminated UK Biobank index,value fields."""
    parsed_ppg = []
    while '|' in raw_ppg:
        index = raw_ppg.index('|')
        value = raw_ppg[:index]
        raw_ppg = raw_ppg[index+1:]
        if ',' in value:
            index = value.index(',')
            value = float(value[index+1:])
            parsed_ppg.append(value)
    parsed_ppg = np.asarray(parsed_ppg, dtype=np.float32)
    return parsed_ppg


def normalize_ppg(parsed_ppg: np.ndarray) -> np.ndarray:
    """Standardize a waveform using the original training normalization."""
    mean_ppg = parsed_ppg.mean()
    std_ppg = parsed_ppg.std()
    normalized_ppg = (parsed_ppg - mean_ppg) / (std_ppg + 1e-8)
    return normalized_ppg
