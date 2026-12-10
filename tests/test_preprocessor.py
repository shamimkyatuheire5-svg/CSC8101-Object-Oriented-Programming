"""Rubric 4: automated tests for preprocessing correctness."""

import numpy as np
from config import DATA_PATH, FEATURE_COLS, ENGINEERED_COLS
from edurisk.data.preprocessor import DataPreprocessor


def test_split_shapes_and_no_nan():
    pre = DataPreprocessor(DATA_PATH)
    split = pre.load_and_preprocess()
    assert split.X_train.shape[1] == len(FEATURE_COLS) + len(ENGINEERED_COLS)
    assert split.X_train.shape[1] == split.X_test.shape[1]
    assert not np.isnan(split.X_train).any()
    assert not np.isnan(split.X_test).any()


def test_class_balance():
    pre = DataPreprocessor(DATA_PATH)
    split = pre.load_and_preprocess()
    dropout_rate = split.y_train.mean()
    assert 0.2 < dropout_rate < 0.5    # ~32% expected


def test_transform_one_roundtrip():
    pre = DataPreprocessor(DATA_PATH)
    pre.load_and_preprocess()
    defaults = pre.get_defaults()
    X = pre.transform_one(defaults)
    assert X.shape == (1, len(FEATURE_COLS) + len(ENGINEERED_COLS))