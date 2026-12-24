from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "loan_status"

NUM_COLS = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
NOMINAL_COLS = ["person_home_ownership", "loan_intent"]
GRADE_COL = ["loan_grade"]
BINARY_COL = ["cb_person_default_on_file"]

FEATURE_COLS = NUM_COLS + NOMINAL_COLS + GRADE_COL + BINARY_COL


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("nom", OneHotEncoder(handle_unknown="ignore"), NOMINAL_COLS),
        ("grade", OrdinalEncoder(categories=[list("ABCDEFG")]), GRADE_COL),
        ("bin", OrdinalEncoder(categories=[["N", "Y"]]), BINARY_COL),
    ])
