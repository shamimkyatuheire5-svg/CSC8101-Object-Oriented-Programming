"""utils/entities.py"""

import streamlit as st
import pandas as pd

# ==============================================================================
# 1. DOMAIN ENTITIES (Encapsulation & Validation)
# ==============================================================================
class StudentRecord:
    """Encapsulates individual student attributes and validation logic."""
    
    def __init__(self, age: int, admission_grade: float, 
                 first_sem_grade: float, second_sem_grade: float, 
                 fees_up_to_date: int):
        self.__age = int(age)
        self.__admission_grade = float(admission_grade)
        self.__first_sem_grade = float(first_sem_grade)
        self.__second_sem_grade = float(second_sem_grade)
        self.__fees_up_to_date = int(fees_up_to_date)

        self.__validate()

    def __validate(self) -> None:
        if not (15 <= self.__age <= 80):
            raise ValueError(f"Age {self.__age} is outside valid range (15-80).")
        if not (0.0 <= self.__admission_grade <= 200.0):
            raise ValueError(f"Admission grade {self.__admission_grade} is invalid.")
        if not (0.0 <= self.__first_sem_grade <= 20.0):
            raise ValueError("First semester grade must be between 0 and 20.")
        if not (0.0 <= self.__second_sem_grade <= 20.0):
            raise ValueError("Second semester grade must be between 0 and 20.")

    @property
    def features(self) -> dict:
        return {
            "Age at enrollment": self.__age,
            "Admission grade": self.__admission_grade,
            "Curricular units 1st sem (grade)": self.__first_sem_grade,
            "Curricular units 2nd sem (grade)": self.__second_sem_grade,
            "Tuition fees up to date": self.__fees_up_to_date,
        }

# ==============================================================================
# 2. UI COMPONENTS (Presentation Layer)
# ==============================================================================
def render_predict_form(defaults: dict) -> dict | None:
    """Renders the Streamlit prediction form and returns payload on submit."""
    
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age at enrollment", 15, 80, int(defaults["Age at enrollment"]))
            gender = st.selectbox("Gender", [0, 1], index=int(defaults["Gender"]),
                                  format_func=lambda x: "Female" if x == 0 else "Male")
            admission = st.number_input("Admission grade", 0.0, 200.0, defaults["Admission grade"])
            daytime = st.selectbox("Attendance", [1, 0], index=int(defaults["Daytime/evening attendance"]),
                                   format_func=lambda x: "Daytime" if x == 1 else "Evening")
        with c2:
            g1 = st.number_input("1st sem grade", 0.0, 20.0, defaults["Curricular units 1st sem (grade)"])
            a1 = st.number_input("1st sem approved", 0, 30, int(defaults["Curricular units 1st sem (approved)"]))
            e1 = st.number_input("1st sem enrolled", 0, 30, int(defaults["Curricular units 1st sem (enrolled)"]))
            ev1 = st.number_input("1st sem evaluations", 0, 50, int(defaults["Curricular units 1st sem (evaluations)"]))
        with c3:
            g2 = st.number_input("2nd sem grade", 0.0, 20.0, defaults["Curricular units 2nd sem (grade)"])
            a2 = st.number_input("2nd sem approved", 0, 30, int(defaults["Curricular units 2nd sem (approved)"]))
            e2 = st.number_input("2nd sem enrolled", 0, 30, int(defaults["Curricular units 2nd sem (enrolled)"]))
            ev2 = st.number_input("2nd sem evaluations", 0, 50, int(defaults["Curricular units 2nd sem (evaluations)"]))

        c4, c5, c6 = st.columns(3)
        with c4:
            fees = st.selectbox("Tuition fees up to date", [1, 0], index=int(defaults["Tuition fees up to date"]),
                                format_func=lambda x: "Yes" if x == 1 else "No")
            debtor = st.selectbox("Debtor", [0, 1], index=int(defaults["Debtor"]),
                                  format_func=lambda x: "No" if x == 0 else "Yes")
        with c5:
            scholarship = st.selectbox("Scholarship holder", [0, 1], index=int(defaults["Scholarship holder"]),
                                       format_func=lambda x: "No" if x == 0 else "Yes")
            displaced = st.selectbox("Displaced", [0, 1], index=int(defaults["Displaced"]),
                                     format_func=lambda x: "No" if x == 0 else "Yes")
        with c6:
            special = st.selectbox("Educational special needs", [0, 1], index=int(defaults["Educational special needs"]),
                                   format_func=lambda x: "No" if x == 0 else "Yes")
            international = st.selectbox("International", [0, 1], index=int(defaults["International"]),
                                         format_func=lambda x: "No" if x == 0 else "Yes")
            marital = st.number_input("Marital status (code)", 1, 6, int(defaults["Marital status"]))

        threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)
        submitted = st.form_submit_button("Score student", type="primary")

    if not submitted:
        return None

    # 1. Create the domain object (validation happens here)
    record = StudentRecord(
        age=age, admission_grade=admission, 
        first_sem_grade=g1, second_sem_grade=g2, 
        fees_up_to_date=fees
    )

    # 2. Merge the validated features with the rest of the ML features
    final_features = record.features
    final_features.update({
        "Gender": gender, "Marital status": marital,
        "International": international, "Scholarship holder": scholarship,
        "Educational special needs": special, "Displaced": displaced,
        "Curricular units 1st sem (approved)": a1,
        "Curricular units 2nd sem (approved)": a2,
        "Curricular units 1st sem (evaluations)": ev1,
        "Curricular units 2nd sem (evaluations)": ev2,
        "Curricular units 1st sem (enrolled)": e1,
        "Curricular units 2nd sem (enrolled)": e2,
        "Debtor": debtor, "Daytime/evening attendance": daytime,
    })

    return {
        "threshold": threshold,
        "record": final_features
    }