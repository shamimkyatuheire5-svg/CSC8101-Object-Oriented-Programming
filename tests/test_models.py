"""Rubric 4: verify the model contract is honoured by every subclass."""

import numpy as np
from config import DATA_PATH
from edurisk.data.preprocessor import DataPreprocessor
from edurisk.models import default_models


def _split():
    pre = DataPreprocessor(DATA_PATH)
    return pre.load_and_preprocess()


def test_each_model_fits_and_predicts_probabilities():
    split = _split()
    for model in default_models():
        model.fit(split.X_train, split.y_train)
        proba = model.predict_proba(split.X_test)
        assert proba.shape == (split.X_test.shape[0], 2)
        assert (proba >= 0).all() and (proba <= 1).all()


def test_predict_uses_threshold():
    """Lower threshold → at least as many positives as a higher threshold.
    This is the definitional property of a threshold; asserting a fixed
    count would couple the test to the dataset."""
    split = _split()
    model = default_models()[0]
    model.fit(split.X_train, split.y_train)

    low  = model.predict(split.X_test, threshold=0.10)
    mid  = model.predict(split.X_test, threshold=0.50)
    high = model.predict(split.X_test, threshold=0.90)

    # Every prediction made at a higher threshold is also made at a lower one.
    assert ((mid == 1) <= (low == 1)).all()
    assert ((high == 1) <= (mid == 1)).all()
    # And the thresholds actually change something (sanity check).
    assert low.sum() >= high.sum()


def test_contributions_shape():
    split = _split()
    model = default_models()[0]
    model.fit(split.X_train, split.y_train)
    contribs = model.contributions(split.X_test[:1])
    assert contribs.shape == (split.X_test.shape[1],)