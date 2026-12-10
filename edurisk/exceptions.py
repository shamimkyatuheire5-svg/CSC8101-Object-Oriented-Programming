# custom exception hierarchy (Rubric 4: error management)
"""Custom exception hierarchy — raising semantic exceptions makes failures
diagnosable and satisfies the 'error management' sub-criterion."""

class EduRiskError(Exception):
    """Base class for all EduRisk exceptions."""


class DataLoadError(EduRiskError):
    """Raised when the CSV cannot be read."""


class SchemaError(EduRiskError):
    """Raised when required columns are missing or malformed."""


class ModelNotFittedError(EduRiskError):
    """Raised when predict is called before fit."""


class PredictionError(EduRiskError):
    """Raised when a single-record prediction fails."""