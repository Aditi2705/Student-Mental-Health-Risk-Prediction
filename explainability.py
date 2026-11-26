"""
Explainable AI (XAI) helpers for the Student Mental Health Risk Predictor.

The saved model (`mental_health_model.pkl`) is a plain multinomial
`sklearn.linear_model.LogisticRegression` with 3 classes and no preprocessing
pipeline.

WHAT IS EXPLAINED (and why it is not the raw class logit)
---------------------------------------------------------
For each class k the explained quantity is the **one-vs-rest log-odds**

    f_k(x) = g_k(x) - logsumexp_{j != k} g_j(x)

where `g` is the model's decision function. This is the quantity that decides
whether class k is actually predicted: f_k(x) > 0 exactly when class k beats
every alternative combined.

Explaining the raw logit `g_k` on its own is a trap in a softmax model, because
`g_k` says nothing about the competition. This model makes that concrete: the
Moderate-Risk logit barely moves across the whole Academic Stress range
(18.77 -> 18.11), while the Low-Risk logit collapses (33.75 -> 0.33). A
prediction flips to Moderate because Low Risk falls away, not because Moderate
rises - so attributions against `g_1` reported the flat slope's sign and read
backwards ("Academic Stress 5/5 -> away from Moderate Risk"). Against `f_1`
the same feature correctly reads as pushing toward Moderate Risk.

Probability space is not an option here: the model saturates (probabilities of
0.000 / 1.000), so probability-space attributions collapse to ~0 and the
ranking becomes noise. Log-odds keeps the resolution.

`f_k` is non-linear (logsumexp), so `LinearExplainer` no longer applies and
`shap.explainers.Exact` is used instead. With 10 features that is 2**10
coalitions - exact Shapley values, no sampling approximation, ~0.7s per
prediction.

This module deliberately contains no Streamlit code so it stays testable and
reusable; caching is handled by the caller.
"""

import numpy as np
import pandas as pd
import shap
from scipy.special import logsumexp

# Mapping from the model's raw feature names to student-facing labels.
# The KEYS must match `model.feature_names_in_`; the internal order is never
# changed here - only the displayed text.
HUMAN_READABLE_NAMES = {
    "Age": "Age",
    "Gender": "Gender",
    "Sleep_Hours": "Sleep Hours",
    "Study_Hours": "Study Hours",
    "Screen_Time_Hours": "Screen Time",
    "Academic_Stress_Level": "Academic Stress",
    "Physical_Activity_Hours": "Physical Activity",
    "Family_Support_Level": "Family Support",
    "Social_Interaction_Level": "Social Interaction",
    "Financial_Stress_Level": "Financial Stress",
}

# --- Display-only value formatting ------------------------------------------
# This metadata describes how to PRINT a raw feature value so the student can
# read it ("5/5", "6 hrs", "Female"). It carries NO risk semantics: it is never
# consulted to decide whether a feature helped or hurt the prediction. The
# direction always comes from the signed SHAP value for the predicted class,
# because only the model knows how it uses a feature.
LIKERT_FEATURES = {
    "Academic_Stress_Level",
    "Family_Support_Level",
    "Social_Interaction_Level",
    "Financial_Stress_Level",
}

HOURLY_FEATURES = {
    "Sleep_Hours",
    "Study_Hours",
    "Screen_Time_Hours",
    "Physical_Activity_Hours",
}

LIKERT_MAX = 5
GENDER_DISPLAY = {0: "Male", 1: "Female"}


def format_feature_value(raw_name, value):
    """
    Render a raw model input as human-readable text.

    Presentation only - the wording of the value never implies a direction of
    risk. `Family Support (5/5)` states what the student entered; whether that
    5 pushed toward or away from the predicted class is answered by SHAP.
    """
    number = float(value)

    if raw_name in LIKERT_FEATURES:
        return "{:g}/{}".format(number, LIKERT_MAX)
    if raw_name in HOURLY_FEATURES:
        return "{:g} hrs".format(number)
    if raw_name == "Gender":
        return GENDER_DISPLAY.get(int(number), "{:g}".format(number))
    return "{:g}".format(number)


# Fallback order, used only if the pickled model carries no feature names.
# Identical to the array built in app.py.
DEFAULT_FEATURE_ORDER = [
    "Age",
    "Gender",
    "Sleep_Hours",
    "Study_Hours",
    "Screen_Time_Hours",
    "Academic_Stress_Level",
    "Physical_Activity_Hours",
    "Family_Support_Level",
    "Social_Interaction_Level",
    "Financial_Stress_Level",
]

RISK_LABELS = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}

TARGET_COLUMN = "Mental_Health_Risk"
GENDER_ENCODING = {"Male": 0, "Female": 1}  # same mapping used during training


def get_model_feature_names(model):
    """Return the exact feature order the model was trained on."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return list(DEFAULT_FEATURE_ORDER)
    return [str(n) for n in names]


def to_display_name(raw_name):
    """Convert a raw model feature name into a student-facing label."""
    return HUMAN_READABLE_NAMES.get(raw_name, raw_name.replace("_", " "))


def load_background_data(csv_path, feature_names, n_samples=1000, random_state=42):
   
    frame = pd.read_csv(csv_path)
    if TARGET_COLUMN in frame.columns:
        frame = frame.drop(columns=[TARGET_COLUMN])
    frame["Gender"] = frame["Gender"].map(GENDER_ENCODING)
    frame = frame[feature_names].dropna()

    if n_samples is not None and len(frame) > n_samples:
        frame = frame.sample(n_samples, random_state=random_state)
    return frame


def one_vs_rest_log_odds(model):
   

    def explained_function(data):
        logits = model.decision_function(np.asarray(data, dtype=float))
        logits = np.atleast_2d(logits)
        return np.stack(
            [
                logits[:, k] - logsumexp(np.delete(logits, k, axis=1), axis=1)
                for k in range(logits.shape[1])
            ],
            axis=1,
        )

    return explained_function


def build_explainer(model, background_data):
   
    masker = shap.maskers.Independent(background_data, max_samples=len(background_data))
    return shap.explainers.Exact(one_vs_rest_log_odds(model), masker)


def _select_class_values(shap_values, class_index, n_features, n_classes=None):
   
    values = np.asarray(shap_values)

    if values.ndim == 3:
        # (samples, features, classes) - the layout this model actually returns
        if values.shape[1] == n_features and (
            n_classes is None or values.shape[2] == n_classes
        ):
            return np.array(values[0, :, class_index])
        # (classes, samples, features)
        if values.shape[2] == n_features and (
            n_classes is None or values.shape[0] == n_classes
        ):
            return np.array(values[class_index, 0, :])
        raise ValueError(
            "Unrecognised SHAP value shape {} for {} features / {} classes".format(
                values.shape, n_features, n_classes
            )
        )

    if values.ndim == 2:
        # Single-output model: (samples, features)
        if values.shape == (1, n_features):
            return np.array(values[0])
        # (features, classes)
        if values.shape[0] == n_features:
            return np.array(values[:, class_index])

    return np.array(values).reshape(-1)[:n_features]


def _select_base_value(base_values, class_index):
    """Pick the baseline (expected value) matching the explained class."""
    base = np.asarray(base_values).reshape(-1)
    if base.size == 1:
        return float(base[0])
    return float(base[class_index])


def describe_effect(shap_value, predicted_class):
   
    label = RISK_LABELS.get(predicted_class, str(predicted_class))
    # The icons mark direction only (toward / away), never "bad" / "good". A
    # red-vs-green pair would silently reintroduce a risk axis and read wrongly
    # when the predicted class is Low Risk, where "toward" is the good outcome.
    if shap_value >= 0:
        return ("Toward {}".format(label), "➡️")
    return ("Away from {}".format(label), "⬅️")


def build_statement(display_name, display_value, effect):
   
    return "{} ({}) → pushed the model {}".format(
        display_name, display_value, phrase_effect(effect)
    )


def phrase_effect(effect):
   
    return effect[:1].lower() + effect[1:]


def get_shap_explanation(model, input_data, feature_names, explainer):
    
    features = np.asarray(input_data, dtype=float).reshape(1, -1)
    n_features = features.shape[1]

    predicted_class = int(model.predict(features)[0])

    explanation = explainer(features)
    n_classes = len(getattr(model, "classes_", [0]))
    class_shap = _select_class_values(
        explanation.values, predicted_class, n_features, n_classes
    )
    base_value = _select_base_value(explanation.base_values, predicted_class)

    contributions = pd.DataFrame(
        {
            "Feature": list(feature_names),
            "Factor": [to_display_name(name) for name in feature_names],
            "Value": features[0],
            "Display_Value": [
                format_feature_value(name, value)
                for name, value in zip(feature_names, features[0])
            ],
            "SHAP": np.asarray(class_shap, dtype=float),
        }
    )
    contributions["Abs_SHAP"] = contributions["SHAP"].abs()

    # Direction is read off the SHAP value for the PREDICTED class only. The
    # feature's own value is carried alongside for display and plays no part in
    # choosing the wording.
    effects = [describe_effect(v, predicted_class) for v in contributions["SHAP"]]
    contributions["Effect"] = [effect for effect, _ in effects]
    contributions["Icon"] = [icon for _, icon in effects]
    contributions["Statement"] = [
        build_statement(row.Factor, row.Display_Value, row.Effect)
        for row in contributions.itertuples()
    ]

    # Rank by importance = |SHAP| for the PREDICTED class, largest first.
    # Nothing here is hard-coded: the order is recomputed from the SHAP values
    # of this specific input, so it changes when the student's input changes.
    # `kind="stable"` keeps ties in the model's feature order rather than an
    # arbitrary one, so identical inputs always render identically.
    contributions = contributions.sort_values(
        "Abs_SHAP", ascending=False, kind="stable"
    ).reset_index(drop=True)
    contributions.insert(0, "Rank", np.arange(1, len(contributions) + 1))

    # --- Self-check ---------------------------------------------------------
    # The displayed direction must be a pure function of the SHAP sign. This
    # re-derives it independently and fails loudly if the two ever disagree,
    # so a future edit cannot reintroduce a value-based rule unnoticed.
    expected = [
        ("Toward " if value >= 0 else "Away from ")
        + RISK_LABELS.get(predicted_class, str(predicted_class))
        for value in contributions["SHAP"]
    ]
    mismatch = [
        (feature, shap_value, effect)
        for feature, shap_value, effect, want in zip(
            contributions["Feature"], contributions["SHAP"],
            contributions["Effect"], expected
        )
        if effect != want
    ]
    if mismatch:
        raise AssertionError("direction does not match SHAP sign: {}".format(mismatch))

    # Additivity: base + sum(contributions) must reproduce the explained
    # quantity - the one-vs-rest log-odds of the predicted class - computed
    # directly from the model. If this ever drifts, the explanation is no
    # longer describing this model, so it fails rather than rendering numbers
    # that only look plausible.
    reconstructed = base_value + float(contributions["SHAP"].sum())
    target = float(one_vs_rest_log_odds(model)(features)[0][predicted_class])
    if not np.isclose(reconstructed, target, rtol=1e-6, atol=1e-6):
        raise AssertionError(
            "SHAP additivity broken for class {}: base + sum(SHAP) = {:.6f} "
            "but the model gives {:.6f}".format(predicted_class, reconstructed, target)
        )

    return {
        "predicted_class": predicted_class,
        "predicted_label": RISK_LABELS.get(predicted_class, str(predicted_class)),
        "base_value": base_value,
        "contributions": contributions,
    }
