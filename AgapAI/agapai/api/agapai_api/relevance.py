"""Semantic retrieval gate; reuse the application's local NLLB and BART models."""
from math import isfinite

# Study: Define physical-disaster interpretations that can pass the semantic gate.
DISASTER_LABELS = (
    "physical flooding with water",
    "a destructive fire burning buildings",
    "an earthquake, typhoon, or landslide",
)
# Study: Provide figurative and unrelated interpretations that compete against the disaster labels.
NON_DISASTER_LABELS = (
    "money or wealth described figuratively as a flood",
    "shopping, entertainment, or other non-disaster topics",
)
# Require the winning interpretation to be a physical disaster, not merely
# a high score against a single broad negative label. Still needs validation
# on a representative labeled dataset; these are not calibrated probabilities.
# Study: Require this winning-label score without treating it as a calibrated probability of an incident.
RELEVANCE_THRESHOLD = 0.60


# Study: Use local_models.py to translate and score a geographically eligible candidate for literal disaster relevance.
def analyze_disaster_relevance(text):
    # Study: Import shared cleaning, language detection, translation, and classifier helpers.
    from agapai_api.local_models import (
        clean_for_classification, detect_source_language_code,
        get_zero_shot_classifier, translate_text,
    )

    # Study: Remove link and mention patterns while retaining hashtag words before scoring.
    cleaned = clean_for_classification(text)
    # Study: Reject empty cleaned input instead of running inference on it.
    if not cleaned:
        return {"relevant": False, "confidence": 0.0, "label": NON_DISASTER_LABELS[-1]}
    # Study: Choose a source-language code for the translation helper.
    source = detect_source_language_code(cleaned)
    # Study: Translate into English when necessary for the semantic label comparison.
    english = translate_text(cleaned, source, "eng_Latn")
    # Study: Raise a model-check failure if translation produces no usable text.
    if not english or not english.strip():
        raise ValueError("Empty relevance translation")
    # Study: Compare the text against all positive and negative labels with a single competing classification.
    result = get_zero_shot_classifier()(
        english, candidate_labels=list(DISASTER_LABELS + NON_DISASTER_LABELS),
        hypothesis_template="This text is about {}.", multi_label=False,
    )
    # Study: Associate each returned label with its numeric score.
    scores = dict(zip(result["labels"], result["scores"]))
    scores = {label: float(scores[label]) for label in DISASTER_LABELS + NON_DISASTER_LABELS}
    # Study: Reject invalid numeric scores before applying the acceptance rule.
    if not all(isfinite(score) and 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Invalid relevance scores")
    # Study: Choose the highest-scoring interpretation across disaster and non-disaster labels.
    label = max(scores, key=scores.get)
    confidence = scores[label]
    # Study: Return relevance only if the winning label is a disaster and its score reaches the threshold.
    return {
        "relevant": label in DISASTER_LABELS and confidence >= RELEVANCE_THRESHOLD,
        "confidence": confidence,
        "label": label,
        "scores": scores,
        "source_language": source,
        "translated_text": english,
        "threshold": RELEVANCE_THRESHOLD,
    }
