"""
Personalised recommendations for the Student Mental Health Risk Predictor.

Two independent pieces of information decide what a student is shown:

1. **The student's own value, read with that feature's real meaning.**
   Each feature declares its own "direction of concern". High Academic Stress
   and *low* Family Support are both worth a suggestion; a high Family Support
   is not. There is deliberately no global "higher value = higher risk" rule,
   because it would be wrong for the protective features (Family Support,
   Social Interaction) and meaningless for Study Hours, where both ends of the
   range deserve a different comment.

2. **How much that feature moved this particular prediction**, taken from the
   SHAP value for the predicted class (see `explainability.py`). This decides
   the ORDER: of the factors that qualify, the ones the model actually leaned
   on are shown first.

The risk category itself never selects the suggestions - it only adds a closing
support note. Two students with the same predicted class therefore see
different content whenever their inputs differ.

Nothing here is medical advice: the wording describes habits and support
options, never a diagnosis, a cause, or a treatment.

This module contains no Streamlit code so it stays testable and reusable.
"""

import numpy as np
import pandas as pd

import explainability as xai

# Weighting between the two signals above when ranking. SHAP leads because the
# brief is to prioritise what influenced the prediction, but severity keeps a
# genuinely extreme value (say 3 hours of sleep) from being buried under a
# feature the model happened to weight slightly more.
SHAP_WEIGHT = 0.6
SEVERITY_WEIGHT = 0.4

# Every triggered band gets at least this much severity, so "just over the
# line" still scores above an untriggered feature.
MIN_SEVERITY = 0.15

DEFAULT_MAX_ITEMS = 5
DEFAULT_MIN_ITEMS = 3


def _ramp(value, start, end):
    """
    Map `value` onto 0..1 as it travels from `start` (just triggered) to `end`
    (the far end of the dataset's range). Works in both directions, so a "low
    sleep" band can ramp downward and a "high stress" band upward.
    """
    if start == end:
        return 1.0
    fraction = (float(value) - start) / (end - start)
    return float(np.clip(fraction, 0.0, 1.0))


class Band:
    """
    One recommendation rule for one feature, over one part of its range.

    `applies` and `severity` are written per feature, using that feature's own
    meaning - which is what keeps a high Family Support out of the suggestions
    while a high Academic Stress goes in.
    """

    def __init__(self, icon, title, applies, severity, observation, suggestion,
                 kind="focus"):
        self.icon = icon
        self.title = title
        self.applies = applies
        self.severity = severity
        self.observation = observation
        self.suggestion = suggestion
        self.kind = kind  # "focus" = something to work on, "strength" = keep it up


# --- The rule book -----------------------------------------------------------
# Thresholds are read off the training data's own distribution (50k rows):
#   Sleep 3-9 (median 6) | Study 1-10 (median 5.5) | Screen 1-12 (median 6.5)
#   Physical activity 0-3 (median 1.5) | the four 1-5 scales all sit at median 3
# Features the student cannot act on (Age, Gender) intentionally have no rules.
RECOMMENDATION_RULES = {
    "Sleep_Hours": [
        Band(
            "\U0001F4A4", "Sleep",
            applies=lambda v: v < 6.5,
            severity=lambda v: _ramp(v, 6.5, 3.0),
            observation="Your reported sleep duration is on the lower side compared "
                        "with most students in the dataset.",
            suggestion="Try keeping a consistent sleep and wake time, even at weekends, "
                       "and give yourself a wind-down period away from screens before "
                       "bed.",
        ),
        Band(
            "\U0001F4A4", "Sleep",
            applies=lambda v: v >= 7.5,
            severity=lambda v: _ramp(v, 7.5, 9.0),
            observation="You are getting a solid amount of sleep.",
            suggestion="Keep protecting that sleep schedule - it is one of the easiest "
                       "routines to lose during exam periods.",
            kind="strength",
        ),
    ],
    "Study_Hours": [
        Band(
            "\U0001F4D6", "Study Load",
            applies=lambda v: v >= 8.0,
            severity=lambda v: _ramp(v, 8.0, 10.0),
            observation="You are studying for long hours each day.",
            suggestion="Long unbroken study blocks tend to lose their value. Try "
                       "shorter focused sessions with real breaks in between, and keep "
                       "some part of the day for something other than study.",
        ),
        Band(
            "\U0001F4D6", "Study Load",
            applies=lambda v: v <= 2.0,
            severity=lambda v: _ramp(v, 2.0, 1.0),
            observation="Your reported study time is quite low, which can make "
                        "coursework harder to stay on top of later in the term.",
            suggestion="A short fixed study slot each day is usually easier to keep "
                       "than an occasional long one. A tutor or study adviser can help "
                       "you put together a realistic schedule.",
        ),
    ],
    "Screen_Time_Hours": [
        Band(
            "\U0001F4F1", "Screen Time",
            applies=lambda v: v >= 8.0,
            severity=lambda v: _ramp(v, 8.0, 12.0),
            observation="You are spending a large part of the day on screens.",
            suggestion="Pick one or two screen-free periods - during meals, or the hour "
                       "before bed - and move some non-essential scrolling into a fixed "
                       "slot instead of spreading it through the day.",
        ),
    ],
    "Academic_Stress_Level": [
        Band(
            "\U0001F4DA", "Academic Stress",
            applies=lambda v: v >= 4,
            severity=lambda v: _ramp(v, 4, 5),
            observation="Your academic stress level is at the higher end of the scale.",
            suggestion="Break large academic tasks into smaller, clearly defined goals, "
                       "schedule regular breaks, and talk to a tutor or academic adviser "
                       "early rather than close to a deadline.",
        ),
        Band(
            "\U0001F4DA", "Academic Stress",
            applies=lambda v: v <= 2,
            severity=lambda v: _ramp(v, 2, 1),
            observation="You are reporting relatively low academic stress.",
            suggestion="Whatever is keeping your workload manageable is worth holding "
                       "on to through the busier parts of the term.",
            kind="strength",
        ),
    ],
    "Physical_Activity_Hours": [
        Band(
            "\U0001F3C3", "Physical Activity",
            applies=lambda v: v < 1.0,
            severity=lambda v: _ramp(v, 1.0, 0.0),
            observation="You are reporting very little physical activity.",
            suggestion="Pick something you actually enjoy rather than a strict routine - "
                       "a walk, cycling, a sport with friends - and start with short "
                       "sessions a few times a week.",
        ),
    ],
    "Family_Support_Level": [
        Band(
            "\U0001F46A", "Family Support",
            applies=lambda v: v <= 2,
            severity=lambda v: _ramp(v, 2, 1),
            observation="You are reporting a low level of family support.",
            suggestion="Support does not have to come from family. Reaching out to one "
                       "person you trust - a friend, a mentor, a college counsellor - is "
                       "a reasonable first step, and student services can point you to "
                       "what is available.",
        ),
        Band(
            "\U0001F46A", "Family Support",
            applies=lambda v: v >= 4,
            severity=lambda v: _ramp(v, 4, 5),
            observation="You are reporting a strong level of family support.",
            suggestion="That is a real resource - staying in regular contact matters "
                       "most during the stretches when you least feel like reaching out.",
            kind="strength",
        ),
    ],
    "Social_Interaction_Level": [
        Band(
            "\U0001F91D", "Social Interaction",
            applies=lambda v: v <= 2,
            severity=lambda v: _ramp(v, 2, 1),
            observation="You are reporting a low level of social interaction.",
            suggestion="One regular, low-pressure point of contact each week - a study "
                       "group, a club, a standing catch-up with a friend - is usually "
                       "easier to sustain than trying to be social all at once.",
        ),
        Band(
            "\U0001F91D", "Social Interaction",
            applies=lambda v: v >= 4,
            severity=lambda v: _ramp(v, 4, 5),
            observation="You are staying socially connected.",
            suggestion="Keep those connections going - they are easy to let slip when "
                       "deadlines pile up.",
            kind="strength",
        ),
    ],
    "Financial_Stress_Level": [
        Band(
            "\U0001F4B0", "Financial Stress",
            applies=lambda v: v >= 4,
            severity=lambda v: _ramp(v, 4, 5),
            observation="You are reporting a high level of financial stress.",
            suggestion="Most colleges have a financial aid or student welfare office "
                       "that can talk through hardship funds, payment plans or "
                       "part-time work options - it is worth asking what exists before "
                       "assuming nothing does.",
        ),
    ],
}

# Closing note per predicted class. This is the ONLY place the risk category is
# used, and it adds context - it never replaces or reorders the suggestions
# above, which come from the student's own factors.
SUPPORT_NOTES = {
    0: "Your responses point to habits that are broadly working for you. The "
       "suggestions above are about keeping them steady rather than fixing "
       "anything.",
    1: "If any of the areas above have been weighing on you for a while, it is "
       "reasonable to talk it through with a counsellor or your student support "
       "service - you do not need to be in crisis to use them.",
    2: "Several of the areas above are stacking up at once. Please consider "
       "speaking with a qualified mental-health professional, a college "
       "counsellor, or your student support service - they can look at your "
       "situation properly, which a screening tool cannot.",
}


def build_support_note(predicted_class):
    """Return the closing, class-level note (context only), or None."""
    return SUPPORT_NOTES.get(int(predicted_class))


def _shap_lookup(shap_values, feature_names):
    """Map feature name -> signed SHAP value for the predicted class."""
    values = np.asarray(shap_values, dtype=float).reshape(-1)
    return dict(zip(feature_names, values))


def generate_recommendations(
    input_data,
    shap_values,
    feature_names,
    predicted_class=None,
    max_items=DEFAULT_MAX_ITEMS,
    min_items=DEFAULT_MIN_ITEMS,
):
    """
    Build a short, ranked list of personalised recommendations.

    Parameters
    ----------
    input_data : array-like
        The student's raw inputs, in the model's feature order - either
        (1, n_features) as passed to `model.predict`, or a flat 1-D array.
    shap_values : array-like of shape (n_features,)
        Signed SHAP values **for the predicted class**, in the same feature
        order. `explainability.get_shap_explanation` already produces exactly
        this in `contributions["SHAP"]`.
    feature_names : list of str
        Raw model feature names, same order as the two arrays above.
    predicted_class : int, optional
        Used only for the closing support note and the toward/away-from
        wording; it never selects or reorders suggestions.
    max_items, min_items : int
        Roughly how many suggestions to show. Items are added above `min_items`
        only while they are genuinely triggered.

    Returns
    -------
    list of dict, highest priority first, each with:
        feature, title, icon, display_value, observation, suggestion,
        shap, effect, severity, priority, kind
    """
    values = np.asarray(input_data, dtype=float).reshape(-1)
    if len(values) != len(feature_names):
        raise ValueError(
            "input_data has {} values but {} feature names were given".format(
                len(values), len(feature_names)
            )
        )

    shap_by_feature = _shap_lookup(shap_values, feature_names)
    value_by_feature = dict(zip(feature_names, values))

    # Normalise |SHAP| against the strongest *actionable* feature, so the
    # weighting is not dominated by a feature nobody can act on.
    actionable = [name for name in feature_names if name in RECOMMENDATION_RULES]
    strongest = max(
        (abs(shap_by_feature.get(name, 0.0)) for name in actionable), default=0.0
    )

    candidates = []
    for name in actionable:
        value = value_by_feature[name]
        for band in RECOMMENDATION_RULES[name]:
            if not band.applies(value):
                continue

            severity = max(MIN_SEVERITY, float(np.clip(band.severity(value), 0.0, 1.0)))
            shap_value = float(shap_by_feature.get(name, 0.0))
            shap_weight = abs(shap_value) / strongest if strongest > 0 else 0.0

            # Ranking = "how much did the model lean on this?" blended with
            # "how far from typical is the student's own value?".
            priority = SHAP_WEIGHT * shap_weight + SEVERITY_WEIGHT * severity

            effect = None
            if predicted_class is not None:
                effect, _icon = xai.describe_effect(shap_value, predicted_class)

            candidates.append(
                {
                    "feature": name,
                    "title": band.title,
                    "icon": band.icon,
                    "display_value": xai.format_feature_value(name, value),
                    "observation": band.observation,
                    "suggestion": band.suggestion,
                    "shap": shap_value,
                    "effect": effect,
                    "severity": severity,
                    "priority": priority,
                    "kind": band.kind,
                }
            )
            break  # at most one band per feature

    # Things to work on come first; encouragement fills the list only if there
    # is room, so a struggling student is never shown praise ahead of help.
    focus = [item for item in candidates if item["kind"] == "focus"]
    strengths = [item for item in candidates if item["kind"] == "strength"]
    focus.sort(key=lambda item: item["priority"], reverse=True)
    strengths.sort(key=lambda item: item["priority"], reverse=True)

    selected = focus[:max_items]
    if len(selected) < min_items:
        selected += strengths[: min_items - len(selected)]
    return selected[:max_items]


def recommendations_from_explanation(explanation, max_items=DEFAULT_MAX_ITEMS,
                                     min_items=DEFAULT_MIN_ITEMS):
    """
    Convenience wrapper over the dict returned by
    `explainability.get_shap_explanation`.

    The `contributions` frame already carries the raw feature name, the entered
    value and the SHAP value for the predicted class, so nothing has to be
    recomputed or re-ordered here.
    """
    frame = explanation["contributions"]
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("explanation['contributions'] must be a DataFrame")

    return generate_recommendations(
        input_data=frame["Value"].to_numpy(),
        shap_values=frame["SHAP"].to_numpy(),
        feature_names=list(frame["Feature"]),
        predicted_class=explanation["predicted_class"],
        max_items=max_items,
        min_items=min_items,
    )
