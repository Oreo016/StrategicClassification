"""
Data loading and caching utilities for the Adult Income dataset.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from urllib.request import urlretrieve
import tempfile

from .utils import get_data_dir


# UCI ML Repository Adult dataset URLs
ADULT_TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
ADULT_TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
ADULT_NAMES_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names"

# Column names for the Adult dataset
COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income"
]


def download_adult_dataset(force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download the Adult Income dataset from UCI ML Repository and cache it locally.
    
    Args:
        force: If True, re-download even if cached
        
    Returns:
        Tuple of (train_df, test_df) DataFrames
    """
    data_dir = get_data_dir()
    train_path = data_dir / "adult_train.csv"
    test_path = data_dir / "adult_test.csv"
    
    # If cached and not forced, load from disk
    if train_path.exists() and test_path.exists() and not force:
        print(f"Loading cached Adult dataset from {data_dir}")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        return train_df, test_df
    
    print("Downloading Adult dataset from UCI ML Repository...")
    
    # Download training data
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', delete=False) as tmp:
            tmp_path = tmp.name
        urlretrieve(ADULT_TRAIN_URL, tmp_path)
        train_df = pd.read_csv(tmp_path, names=COLUMN_NAMES, skipinitialspace=True)
        os.unlink(tmp_path)
    except Exception as e:
        raise RuntimeError(f"Failed to download training data: {e}")
    
    # Download test data
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', delete=False) as tmp:
            tmp_path = tmp.name
        urlretrieve(ADULT_TEST_URL, tmp_path)
        # Test file has a header line to skip
        test_df = pd.read_csv(tmp_path, names=COLUMN_NAMES, skipinitialspace=True, skiprows=1)
        os.unlink(tmp_path)
    except Exception as e:
        raise RuntimeError(f"Failed to download test data: {e}")
    
    # Clean up income labels (remove period from test set)
    train_df["income"] = train_df["income"].str.strip()
    test_df["income"] = test_df["income"].str.strip().str.rstrip(".")
    
    # Cache to disk
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Dataset cached at {data_dir}")
    print(f"Training set: {train_df.shape}")
    print(f"Test set: {test_df.shape}")
    
    return train_df, test_df


def load_adult_dataset(force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the Adult Income dataset.
    
    Args:
        force: If True, re-download from source
        
    Returns:
        Tuple of (train_df, test_df) DataFrames
    """
    return download_adult_dataset(force=force)


def get_dataset_info() -> dict:
    """Get basic information about the Adult dataset."""
    return {
        "url": ADULT_TRAIN_URL,
        "target": "income",
        "target_values": [">50K", "<=50K"],
        "num_features": len(COLUMN_NAMES) - 1,
        "num_samples_train": 30961,
        "num_samples_test": 15060,
    }
