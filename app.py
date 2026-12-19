"""Streamlit app for the INTE41043 synthetic student results practical."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student early warning", page_icon="📘", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1160px; padding-top: 3rem; padding-bottom: 1.5rem;}
.eyebrow {color:#118477; font-weight:700; font-size:0.78rem; letter-spacing:.12em;}
div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
    background-color:#096e65; border-color:#096e65; color:white;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    # Load only the fitted pipeline exported by the corresponding notebook.
    return joblib.load(Path(__file__).with_name("model.pkl"))


model = load_model()
features = list(model.feature_names_in_)
preprocessor = model.named_steps["preprocess"]
encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
category_names = ["part_time_job", "internet_access", "al_stream"]
options = dict(zip(category_names, encoder.categories_))

st.markdown('<div class="eyebrow">FACULTY &nbsp; / &nbsp; STUDENT SUPPORT</div>',
            unsafe_allow_html=True)
st.title("Student early warning")
st.caption("Final examination · Synthetic practice data only. Do not enter real student details.")


def number(label, key, maximum=None):
    return st.number_input(label, min_value=0.0, max_value=maximum, value=None,
                           step=0.1, format="%.2f", placeholder="Enter value", key=key)


def category(label, key):
    return st.selectbox(label, options[key], index=None, placeholder="Choose an option", key=key)


# Submit all fields in one request so edits cannot interrupt a prediction.
with st.form("student_details", clear_on_submit=False, border=False):
    left, right, summary = st.columns([1, 1, 1.1], gap="large")
    values = {}
    with left:
        st.subheader("Coursework")
        values["attendance_pct"] = number("Attendance (%)", "attendance_pct", 100.0)
        values["study_hours_week"] = number("Study hours per week", "study_hours_week", 168.0)
        values["assignment_avg"] = number("Assignment average (%)", "assignment_avg", 100.0)
        values["mid_exam_mark"] = number("Mid-exam mark (out of 100)", "mid_exam_mark", 100.0)
        values["lab_hours_week"] = number("Lab hours per week", "lab_hours_week", 168.0)
    with right:
        st.subheader("Study context")
        values["part_time_job"] = category("Part-time job", "part_time_job")
        values["internet_access"] = category("Internet access", "internet_access")
        values["distance_km"] = number("Travel distance (km)", "distance_km")
        values["al_stream"] = category("A/L stream", "al_stream")
        values["sleep_hours"] = number("Sleep per night (hours)", "sleep_hours", 24.0)
    with summary:
        with st.container(border=True):
            st.subheader("Exam prediction")
            if st.form_submit_button("Predict", type="primary", use_container_width=True):
                if any(value is None for value in values.values()):
                    st.warning("Complete all 10 fields, then select Predict.")
                else:
                    row = pd.DataFrame([values], columns=features)
                    predicted = int(model.predict(row)[0])
                    pass_index = list(model.classes_).index(1)
                    probability = float(model.predict_proba(row)[0, pass_index])
                    st.caption("Last submission · Select Predict again after editing inputs.")
                    st.metric("Predicted class", "Pass" if predicted == 1 else "Fail")
                    st.metric("Probability of passing", f"{probability:.2%}")
                    st.progress(probability)
                    if predicted == 0:
                        st.info("Consider a supportive check-in about coursework and study time.")
                    else:
                        st.caption("Keep support available and review progress regularly.")
            else:
                st.caption("Enter all 10 values and select Predict to see the estimated chance of passing.")
        st.caption("For practice only. This estimate does not determine a grade.")
