# single source of truth
"""Project-wide configuration. Keeping this separate lets models, data
code and the UI all reference the same feature list and constants."""

from pathlib import Path

# ---- paths ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_data.csv"

# ---- ML constants ---------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
POSITIVE_LABEL = "Dropout"          # anything else -> 0
NEGATIVE_LABELS = ("Enrolled", "Graduate")

# ---- raw feature columns (as they appear in the CSV after strip) ----------
FEATURE_COLS = (
    # demographics
    "Age at enrollment", "Gender", "Marital status", "International",
    "Scholarship holder", "Educational special needs", "Displaced",
    # academic / continuous assessment
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 2nd sem (enrolled)",
    # fee-payment status
    "Tuition fees up to date", "Debtor",
    # attendance mode
    "Daytime/evening attendance",
)

# ---- engineered features (created in the preprocessor) --------------------
ENGINEERED_COLS = (
    "approval_ratio_1", "approval_ratio_2", "grade_delta", "total_approved",
)

# ---- column typing for ColumnTransformer ---------------------------------
BINARY_COLS = (
    "Gender", "International", "Scholarship holder",
    "Educational special needs", "Displaced", "Tuition fees up to date",
    "Debtor", "Daytime/evening attendance",
)
CONTINUOUS_COLS = tuple(c for c in FEATURE_COLS if c not in BINARY_COLS) + ENGINEERED_COLS

TARGET_RAW = "Target"
TARGET_DERIVED = "dropout"