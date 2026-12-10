"""Rubric 4: end-to-end smoke test."""

from config import DATA_PATH
from edurisk.risk.engine import RiskEngine
from edurisk.domain.risk_report import RiskReport


def test_engine_end_to_end():
    engine = RiskEngine().train(DATA_PATH)
    defaults = engine.preprocessor.get_defaults()
    report = engine.predict_one(defaults, student_id="T-001")
    assert isinstance(report, RiskReport)
    assert 0.0 <= report.probability <= 1.0
    assert report.cohort in ("Daytime", "Evening")
    assert len(report.drivers) > 0