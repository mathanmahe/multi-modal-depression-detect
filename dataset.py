"""
# Author: Jonathan Meystrik
# Modified: 
# ---------------------------------------
# Description: dataset loading and processing
"""

import os
import json
import logging
import torch
import numpy as np
import pandas as pd
from typing import List, Optional
from sklearn.utils import resample


from src.args import Config
from src.utils.data import span_to_label, span_list_to_dict

logger = logging.getLogger(__name__)


class Dataset():
    def __init__(self, participant_ids=None, features=None, labels=None):
        self._participant_ids = participant_ids
        self._features = features  # List of [proba_baseline, proba_llm]
        self._labels = labels
        self._partition = None

    def prepare(self, config: Config, partition: str):
        assert partition in ["valid", "test"], "Partition must be 'valid' or 'test'."

        self._partition = partition

        # Determine file paths
        if partition == "valid":
            baseline_file_path = os.path.join(config.baseline_data_dir, config.baseline_valid_file)
            llm_file_path = os.path.join(config.llm_data_dir, config.llm_valid_file)
        elif partition == "test":
            baseline_file_path = os.path.join(config.baseline_data_dir, config.baseline_test_file)
            llm_file_path = os.path.join(config.llm_data_dir, config.llm_test_file)
        else:
            raise ValueError(f"Unknown partition: {partition}")

        logger.info(f"Loading data files: {baseline_file_path}, {llm_file_path}")

        # Correctly load data from JSON
        participant_ids, features, labels = self.load_data_from_json(baseline_file_path, llm_file_path)

        self._participant_ids = participant_ids
        self._features = features
        self._labels = labels

        logger.info(f"Data loaded for partition '{self._partition}', total instances: {len(self._participant_ids)}")

        return self

    def __len__(self):
        return len(self._participant_ids)

    def __getitem__(self, idx):
        return {
            'participant_id': self._participant_ids[idx],
            'features': self._features[idx],
            'label': self._labels[idx]
        }

    def load_data_from_json(self, baseline_file_path: str, llm_file_path: str):
        # Check if files exist
        if not os.path.isfile(baseline_file_path):
            raise FileNotFoundError(f"Baseline file not found: {baseline_file_path}")
        if not os.path.isfile(llm_file_path):
            raise FileNotFoundError(f"LLM file not found: {llm_file_path}")

        with open(baseline_file_path, 'r', encoding='utf-8') as f:
            baseline_preds = json.load(f)
        with open(llm_file_path, 'r', encoding='utf-8') as f:
            llm_preds = json.load(f)

        # Get common participant IDs
        baseline_ids = set(baseline_preds.keys())
        llm_ids = set(llm_preds.keys())
        common_ids = baseline_ids.intersection(llm_ids)

        if not common_ids:
            raise ValueError("No common participant IDs found between baseline and LLM data.")

        participant_ids = list(common_ids)
        participant_ids.sort()  # Optional: sort the IDs for consistency

        features = []
        labels = []

        for pid in participant_ids:
            # Baseline model predictions
            baseline_data = baseline_preds[pid]
            baseline_probas = baseline_data['preds']
            baseline_mean_proba = float(np.mean(baseline_probas))

            # LLM model predictions
            llm_data = llm_preds[pid]
            llm_proba = float(llm_data['preds'][0])

            # True label (assuming it's consistent between the models)
            true_label = int(baseline_data['true_label'])
            llm_true_label = int(llm_data['true_label'])
            if true_label != llm_true_label:
                logger.warning(f"Mismatch in true labels for participant {pid}")
                continue  # Skip this participant

            features.append([baseline_mean_proba, llm_proba])
            labels.append(true_label)

        return participant_ids, features, labels