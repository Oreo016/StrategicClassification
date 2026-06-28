"""
Data preprocessing and feature engineering for the Adult Income dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List, Set


# Features that cannot be strategically modified (protected attributes)
NON_MANIPULABLE_FEATURES = {"age", "race", "sex", "native_country"}

# Strategic features with their default costs
# Cost represents the "difficulty" of changing each feature
STRATEGIC_FEATURES = {
    "education_num": 1.0,      # Difficulty to improve education level
    "hours_per_week": 0.5,     # Difficulty to work more hours
    "capital_gain": 2.0,       # Difficulty to increase capital gains
}


def clean_adult_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Adult dataset.
    
    - Remove rows with missing values (represented as '?')
    - Strip whitespace from string columns
    
    Args:
        df: Raw Adult dataset DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    # Remove rows with missing values (represented as '?')
    df = df.replace(' ?', np.nan)
    df = df.dropna()
    
    # Strip whitespace from string columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()
    
    return df


def encode_target(df: pd.DataFrame, target_col: str = "income") -> Tuple[pd.DataFrame, dict]:
    """
    Encode the target variable (income).
    
    Args:
        df: DataFrame with target column
        target_col: Name of target column
        
    Returns:
        Tuple of (encoded_df, label_mapping)
    """
    df = df.copy()
    
    # Create mapping: >50K -> 1, <=50K -> 0
    label_mapping = {">50K": 1, "<=50K": 0}
    df[target_col] = df[target_col].map(label_mapping)
    
    return df, label_mapping


def get_feature_groups(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Categorize features by type.
    
    Args:
        df: DataFrame
        
    Returns:
        Dictionary with feature groups
    """
    feature_groups = {
        "numeric": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical": df.select_dtypes(include=['object']).columns.tolist(),
    }
    
    # Separate manipulable and non-manipulable numeric features
    numeric_features = set(feature_groups["numeric"])
    feature_groups["manipulable_numeric"] = [f for f in numeric_features if f in STRATEGIC_FEATURES]
    feature_groups["non_manipulable"] = [f for f in df.columns if f in NON_MANIPULABLE_FEATURES]
    
    return feature_groups


def preprocess_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "income",
    test_size: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict, List[str], Dict]:
    """
    Preprocess Adult dataset: clean, encode, and scale features.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        target_col: Target column name
        test_size: Test/train split ratio (unused - using provided split)
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_info, feature_names, preprocessing_info)
    """
    # Clean data
    train_df = clean_adult_data(train_df)
    test_df = clean_adult_data(test_df)
    
    # Encode target
    train_df, _ = encode_target(train_df, target_col)
    test_df, _ = encode_target(test_df, target_col)
    
    # Separate features and target
    X_train_raw = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    
    X_test_raw = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values
    
    # Get feature information
    feature_groups = get_feature_groups(X_train_raw)
    categorical_features = feature_groups["categorical"]
    numeric_features = feature_groups["numeric"]
    
    # One-hot encode categorical features
    X_train_encoded = pd.get_dummies(X_train_raw[numeric_features + categorical_features],
                                      columns=categorical_features,
                                      drop_first=True)
    X_test_encoded = pd.get_dummies(X_test_raw[numeric_features + categorical_features],
                                     columns=categorical_features,
                                     drop_first=True)
    
    # Align test features with training features
    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_encoded)
    X_test_scaled = scaler.transform(X_test_encoded)
    
    feature_names = X_train_encoded.columns.tolist()
    
    preprocessing_info = {
        "scaler": scaler,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "encoded_feature_names": feature_names,
    }
    
    return (X_train_scaled, X_test_scaled, y_train, y_test,
            feature_groups, feature_names, preprocessing_info)


def get_manipulable_feature_indices(feature_names: List[str]) -> np.ndarray:
    """
    Get indices of manipulable features in the encoded feature space.
    
    Args:
        feature_names: List of feature names after encoding
        
    Returns:
        Array of indices for manipulable features
    """
    # Map strategic features to their indices in the encoded space
    indices = []
    for i, name in enumerate(feature_names):
        # Check if this encoded feature corresponds to a manipulable feature
        for strategic_feat in STRATEGIC_FEATURES.keys():
            if name.startswith(strategic_feat):
                indices.append(i)
                break
    
    return np.array(indices)


def get_strategic_feature_costs(
    feature_names: List[str],
    custom_costs: Dict[str, float] = None
) -> Dict[int, float]:
    """
    Map feature indices to their costs.
    
    Args:
        feature_names: List of feature names after encoding
        custom_costs: Optional custom cost dictionary
        
    Returns:
        Dictionary mapping feature index to cost
    """
    costs = custom_costs or STRATEGIC_FEATURES
    
    feature_costs = {}
    for i, name in enumerate(feature_names):
        for feat_name, cost in costs.items():
            if name.startswith(feat_name):
                feature_costs[i] = cost
                break
    
    return feature_costs
