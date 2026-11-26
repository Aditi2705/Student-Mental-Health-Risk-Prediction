import streamlit as st
import numpy as np
import pandas as pd
import joblib

import explainability as xai
import recommendations as recs
import database as db

st.set_page_config(page_title="Mental Health Predictor", layout="wide")

model = joblib.load("mental_health_model.pkl")

# Feature order taken from the trained model itself, so the SHAP explanation
# always lines up with the array built below.
FEATURE_NAMES = xai.get_model_feature_names(model)
DATASET_PATH = "Student_Dataset.csv"

# Feature 4: local assessment history. Safe to call on every rerun - it only
# creates the table if it is missing, so existing history always survives an
# app restart.
db.initialize_database()


@st.cache_resource(show_spinner=False)
def load_explainer():
    """
    Build the SHAP explainer once per session (background data + explainer).

    The Exact explainer's first call pays a one-off setup cost of several
    seconds, so it is warmed up here, inside the cached resource, rather than
    on the first student's prediction.
    """
    background = xai.load_background_data(DATASET_PATH, FEATURE_NAMES)
    explainer = xai.build_explainer(model, background)
    explainer(background.iloc[:1].to_numpy(dtype=float))  # warm-up
    return explainer


st.title("🧠 Student Mental Health Risk Predictor")

# --- Anonymous student identifier ------------------------------------------
# Feature 4 needs a way to group a student's own assessments together. No
# real name or contact detail is requested - the student picks their own
# code, and history is only ever looked up by an exact match on it.
st.sidebar.subheader("🧾 Your Assessment ID")
student_id = st.sidebar.text_input(
    "Create or enter an anonymous ID",
    placeholder="e.g. STU-2031",
    help=(
        "Any code you'll remember - no real name or contact details needed. "
        "It is only used to group your own assessments together."
    ),
    key="student_id",
).strip()

if student_id:
    st.sidebar.caption(f"Tracking history for **{student_id}**.")
else:
    st.sidebar.caption("Enter an ID to save results and view your history.")

st.sidebar.caption(
    "🔒 Keep this ID to yourself - anyone who enters the same ID sees the "
    "same history. This page tracks machine-learning risk predictions, not "
    "a medical or clinical diagnosis."
)

page = st.sidebar.radio(
    "Go to",
    ["🔍 New Assessment", "📈 My Mental Health History"],
)


def render_explanation(data, predicted_class, explanation=None):
    """
    Render the Explainable AI section for the prediction that was just made.

    Any failure here is contained: the prediction shown above stays valid even
    if SHAP cannot produce an explanation.

    `explanation` may be passed in already computed (Feature 4 needs the same
    explanation to decide what was saved) - if it is None, it is computed
    here exactly as before.
    """
    st.markdown("---")
    st.subheader("🔍 Why did the model give this prediction?")

    if explanation is None:
        try:
            explainer = load_explainer()
            explanation = xai.get_shap_explanation(model, data, FEATURE_NAMES, explainer)
        except Exception as error:  # noqa: BLE001 - explanation must never break the app
            st.warning(
                "⚠️ Explanation could not be generated.\n\n"
                "The risk prediction is still available."
            )
            st.caption(f"Details: {error}")
            return

    contributions = explanation["contributions"]
    label = explanation["predicted_label"]

    st.caption(
        f"The factors below explain the model's **{label}** prediction "
        "for the values you entered."
    )

    
    st.markdown("### Major Contributing Factors")
    top_factors = contributions.head(5)

    
    table = top_factors[["Rank", "Factor", "Display_Value", "Effect"]].rename(
        columns={
            "Display_Value": "Your Value",
            "Effect": f"Effect on '{label}'",
        }
    )
    st.table(table)

   
    for _, row in top_factors.iterrows():
        st.markdown(
            f"{row['Icon']} **{row['Factor']}** ({row['Display_Value']}) → "
            f"pushed the model **{xai.phrase_effect(row['Effect'])}**."
        )

    # --- Optional full breakdown --------------------------------------------
    with st.expander("Show all factors"):
        st.dataframe(
            contributions[["Rank", "Factor", "Display_Value", "Effect"]].rename(
                columns={
                    "Display_Value": "Your Value",
                    "Effect": f"Effect on '{label}'",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "The ranking and the direction are recomputed from your input "
            "every time. A factor is listed as *toward* or *away from* "
            f"**{label}** according to the model's own SHAP contribution for "
            "that class — not according to whether the value you entered was high "
            "or low, which would be misleading for supportive factors such as "
            "Family Support and Social Interaction and ambiguous for Sleep "
            "Hours and Physical Activity."
        )

    st.info(
        "These factors describe how this machine-learning model reached its "
        f"**{label}** prediction for your inputs — for example, a factor may "
        f"have contributed *toward* or *away from* **{label}**. They are not "
        "a medical diagnosis, and they do not show that any factor causes a "
        "mental-health outcome in real life."
    )

    # Feature 3: Personalized Recommendations - driven by the same SHAP values.
    render_recommendations(explanation)


def render_recommendations(explanation):
    """
    Render the personalised recommendation section.

    Everything shown here comes from the student's own inputs plus the SHAP
    contributions for the predicted class. The predicted class only supplies
    the closing support note; it never decides which suggestions appear, so two
    students in the same risk band see different content.
    """
    st.markdown("---")
    st.subheader("💡 Personalized Recommendations")

    try:
        items = recs.recommendations_from_explanation(explanation)
    except Exception as error:  # noqa: BLE001 - never break the page over advice
        st.warning("⚠️ Recommendations could not be generated.")
        st.caption(f"Details: {error}")
        return

    if not items:
        st.write(
            "Nothing in your responses stands out as needing attention right now. "
            "Keep up the routines that are working for you."
        )
    else:
        st.write(
            "Based on your responses and the factors influencing the model's "
            "prediction:"
        )

    for item in items:
        st.markdown(f"**{item['icon']} {item['title']} ({item['display_value']})**")
        st.markdown(item["observation"])
        st.markdown(f"**Suggestion:** {item['suggestion']}")
        st.markdown("")

    note = recs.build_support_note(explanation["predicted_class"])
    if note:
        st.info(note)

    st.caption(
        "These are general well-being suggestions, not medical advice, "
        "treatment, or a diagnosis. If something is affecting you, a "
        "counsellor or your student support service is the right place to "
        "take it."
    )


def render_new_assessment():
    st.markdown("Enter your details to assess mental health risk.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("👤 Personal Details")

        age = st.number_input("Age", 17, 30, 20)
        gender = st.selectbox("Gender", ["Male", "Female"])

        st.subheader("📚 Academic & Screen Activity")

        study = st.number_input("Study Hours", 0.0, 12.0, 5.0, step=0.5)
        screen = st.number_input("Screen Time Hours", 0.0, 15.0, 5.0, step=0.5)
        stress = st.number_input("Academic Stress Level (1-5)", 1, 5, 3)

    with col2:
        st.subheader("💤 Lifestyle Factors")

        sleep = st.number_input("Sleep Hours", 0.0, 10.0, 6.0, step=0.5)
        activity = st.number_input("Physical Activity Hours", 0.0, 5.0, 1.0, step=0.5)

        st.subheader("👨‍👩‍👧 Social & Support")

        family = st.number_input("Family Support Level (1-5)", 1, 5, 3)
        social = st.number_input("Social Interaction Level (1-5)", 1, 5, 3)
        financial = st.number_input("Financial Stress Level (1-5)", 1, 5, 3)

    gender_code = 0 if gender == "Male" else 1

    if not student_id:
        st.caption(
            "ℹ️ Enter an anonymous ID in the sidebar to save this result to "
            "your own history."
        )

    if st.button("🔍 Predict Risk"):

        data = np.array(
            [[age, gender_code, sleep, study, screen, stress, activity, family, social, financial]]
        )
        prediction = model.predict(data)
        predicted_class = int(prediction[0])

        if predicted_class == 0:
            result = "Low Risk"
            st.success(f"🟢 {result}")
            st.info("✔ Maintain healthy habits\n✔ Continue good sleep schedule")

        elif predicted_class == 1:
            result = "Moderate Risk"
            st.warning(f"🟡 {result}")
            st.info("⚠ Improve sleep\n⚠ Reduce screen time\n⚠ Manage stress")

        else:
            result = "High Risk"
            st.error(f"🔴 {result}")
            st.info("🚨 Seek support\n🚨 Reduce stress\n🚨 Improve lifestyle")

        # Risk probability for the predicted class, if the model can supply
        # one (LogisticRegression can). Kept optional so a different model
        # type would still save the rest of the assessment.
        risk_probability = None
        if hasattr(model, "predict_proba"):
            try:
                risk_probability = float(model.predict_proba(data)[0][predicted_class])
            except Exception:  # noqa: BLE001 - probability is a nice-to-have
                risk_probability = None

        # Compute the SHAP explanation once here so Feature 4 can save the
        # completed assessment and the display below reuses the same result
        # instead of recomputing it.
        explanation = None
        try:
            explainer = load_explainer()
            explanation = xai.get_shap_explanation(model, data, FEATURE_NAMES, explainer)
        except Exception:  # noqa: BLE001 - render_explanation reports this
            explanation = None

        # Feature 4: save the completed assessment (prediction succeeded,
        # which is the only requirement - SHAP/recommendation issues above
        # are display-only and do not represent a "failed" assessment).
        if student_id:
            try:
                feature_values = dict(zip(FEATURE_NAMES, data[0]))
                assessment_id = db.save_assessment(
                    student_id=student_id,
                    feature_values=feature_values,
                    risk_class=predicted_class,
                    risk_label=result,
                    risk_probability=risk_probability,
                )
                st.caption(f"✅ Saved to your history (assessment #{assessment_id}).")
            except Exception as error:  # noqa: BLE001 - never break the page over saving
                st.warning("⚠️ Could not save this assessment to your history.")
                st.caption(f"Details: {error}")
        else:
            st.caption("ℹ️ Not saved - no assessment ID was entered.")

        # Feature 2: Explainable AI - explains the prediction made just above.
        render_explanation(data, predicted_class, explanation)


def render_history_page():
    st.subheader("📈 My Mental Health History")
    st.caption(
        "This tracks how this machine-learning model has scored your "
        "assessments over time. It is not a medical record and does not "
        "represent a clinical diagnosis of any condition."
    )

    if not student_id:
        st.info("Enter your anonymous ID in the sidebar to view your history.")
        return

    history = db.get_assessment_history(student_id)

    if history.empty:
        st.info(
            "No saved assessments yet for this ID. Complete an assessment on "
            "the **New Assessment** page to start your history."
        )
        return

    history["created_at"] = pd.to_datetime(history["created_at"])

    # --- Assessment table, most recent first --------------------------------
    st.markdown("### Your Assessments")
    table = history.sort_values("created_at", ascending=False).reset_index(drop=True)
    table["When"] = table["created_at"].dt.strftime("%d %b %Y, %H:%M")
    table["Risk Score"] = table["risk_probability"].apply(
        lambda p: f"{p * 100:.0f}%" if pd.notna(p) else "—"
    )
    table["Marker"] = ["🟢 Most recent"] + [""] * (len(table) - 1)
    display_columns = {
        "Marker": "",
        "When": "When",
        "risk_label": "Risk Level",
        "Risk Score": "Model Confidence",
        "study_hours": "Study Hrs",
        "physical_activity_hours": "Activity Hrs",
        "sleep_hours": "Sleep Hrs",
        "academic_stress_level": "Academic Stress",
    }
    st.dataframe(
        table[list(display_columns)].rename(columns=display_columns),
        use_container_width=True,
        hide_index=True,
    )

    # --- Risk score trend -----------------------------------------------
    st.markdown("### Risk Score Trend")
    scored = history.dropna(subset=["risk_probability"]).sort_values("created_at")
    if len(scored) < 2:
        st.info(
            "At least two assessments with a recorded risk score are needed "
            "to show a trend graph. Complete another assessment to see one."
        )
    else:
        chart_data = scored.set_index("created_at")[["risk_probability"]] * 100
        chart_data = chart_data.rename(columns={"risk_probability": "Risk Score (%)"})
        st.line_chart(chart_data)

    # --- Current vs previous ------------------------------------------------
    st.markdown("### Current vs Previous Assessment")
    latest = db.get_latest_assessments(student_id, n=2)
    if len(latest) < 2:
        st.info("Complete one more assessment to see a comparison here.")
    else:
        current, previous = latest.iloc[0], latest.iloc[1]

        def _score_text(row):
            return f"{row['risk_probability'] * 100:.0f}%" if pd.notna(row["risk_probability"]) else "—"

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Current", _score_text(current))
        col_a.caption(current["risk_label"])
        col_b.metric("Previous", _score_text(previous))
        col_b.caption(previous["risk_label"])
        if pd.notna(current["risk_probability"]) and pd.notna(previous["risk_probability"]):
            delta_pts = (current["risk_probability"] - previous["risk_probability"]) * 100
            col_c.metric("Change", f"{delta_pts:+.0f} pts")
        else:
            col_c.metric("Change", "—")

        st.markdown("**Factor changes since your previous assessment:**")
        factor_columns = [
            ("sleep_hours", "Sleep Hours"),
            ("study_hours", "Study Hours"),
            ("screen_time_hours", "Screen Time"),
            ("academic_stress_level", "Academic Stress"),
            ("physical_activity_hours", "Physical Activity"),
            ("family_support_level", "Family Support"),
            ("social_interaction_level", "Social Interaction"),
            ("financial_stress_level", "Financial Stress"),
        ]
        rows = []
        for column, label in factor_columns:
            current_value, previous_value = current[column], previous[column]
            if current_value == previous_value:
                change = "No change"
            elif current_value > previous_value:
                change = "🔺 Increased"
            else:
                change = "🔻 Decreased"
            rows.append(
                {
                    "Factor": label,
                    "Previous": previous_value,
                    "Current": current_value,
                    "Change": change,
                }
            )
        st.table(pd.DataFrame(rows))

        # --- Trend interpretation --------------------------------------------
        st.markdown("### Trend Interpretation")
        recent_scores = scored["risk_probability"].tail(3).tolist()
        if len(recent_scores) < 2:
            st.write("Not enough scored assessments yet to describe a trend.")
        else:
            movement = recent_scores[-1] - recent_scores[0]
            if abs(movement) < 0.05:
                st.info("🔵 Relatively stable — your recent risk scores are close to each other.")
            elif movement < 0:
                st.info("🟢 Improving — your risk score has been trending down recently.")
            else:
                st.info("🟠 Increasing risk — your risk score has been trending up recently.")
            st.caption(
                "This describes the recent pattern in your ML risk scores only. "
                "It is not a medical diagnosis or a clinical assessment of any "
                "mental-health condition."
            )


if page == "🔍 New Assessment":
    render_new_assessment()
else:
    render_history_page()

# Footer
#st.markdown("---")
#st.caption("Developed using Machine Learning & Streamlit")
