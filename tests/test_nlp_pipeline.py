"""Unit and integration tests for MyTravelHelper NLP pipeline."""

import pytest

from modules.config import (
    ASPECT_DEFINITIONS,
    INTENT_LABELS,
    NER_MODEL_ID,
    SENTIMENT_LABELS,
    TOPIC_LABELS,
    ZERO_SHOT_MODEL_ID,
)
from modules.nlp_pipeline import (
    analyze_aspect_sentiment,
    analyze_overall_sentiment,
    analyze_request,
    analyze_review,
    classify_intent,
    detect_topics,
    extract_entities,
    load_ner_pipeline,
    load_zero_shot_pipeline,
)


class FakeZeroShotClassifier:
    """Deterministic stub mimicking Hugging Face zero-shot-classification pipeline."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or []

    def __call__(self, sequences, candidate_labels, **kwargs):
        self.calls.append(
            {
                "sequences": sequences,
                "candidate_labels": list(candidate_labels),
                "kwargs": kwargs,
            }
        )
        if self.responses:
            return self.responses.pop(0)
        return {
            "sequence": sequences,
            "labels": list(candidate_labels),
            "scores": [0.8 / (i + 1) for i in range(len(candidate_labels))],
        }


class FakeNerPipeline:
    """Deterministic stub mimicking Hugging Face token-classification pipeline."""

    def __init__(self, entities=None):
        self.calls = []
        self.entities = entities if entities is not None else []

    def __call__(self, text, **kwargs):
        self.calls.append({"text": text, "kwargs": kwargs})
        return list(self.entities)


def test_config_contains_required_aspects_and_models():
    assert ZERO_SHOT_MODEL_ID == "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    assert NER_MODEL_ID == "Davlan/bert-base-multilingual-cased-ner-hrl"
    assert set(ASPECT_DEFINITIONS.keys()) == {"price", "service", "rooms", "food"}
    assert SENTIMENT_LABELS == ["Positive", "Neutral", "Negative"]
    assert len(TOPIC_LABELS) >= 4
    assert len(INTENT_LABELS) >= 4


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t  "])
def test_empty_input_raises_value_error(bad_text):
    stub_zsc = FakeZeroShotClassifier()
    stub_ner = FakeNerPipeline()

    with pytest.raises(ValueError, match="empty"):
        analyze_review(bad_text, stub_zsc)

    with pytest.raises(ValueError, match="empty"):
        analyze_request(bad_text, stub_zsc, stub_ner)

    assert stub_zsc.calls == []
    assert stub_ner.calls == []


def test_overall_sentiment_returns_top_label_and_scores():
    stub_zsc = FakeZeroShotClassifier(
        [
            {
                "sequence": "Khách sạn rất sạch sẽ và nhân viên thân thiện.",
                "labels": ["Positive", "Neutral", "Negative"],
                "scores": [0.91, 0.06, 0.03],
            }
        ]
    )

    result = analyze_overall_sentiment(
        "Khách sạn rất sạch sẽ và nhân viên thân thiện.", stub_zsc
    )

    assert result["label"] == "Positive"
    assert result["score"] == pytest.approx(0.91)
    assert result["scores"]["Positive"] == pytest.approx(0.91)
    assert stub_zsc.calls[0]["kwargs"].get("truncation") is True


def test_aspect_sentiment_marks_unmentioned_aspects_and_scores_mentioned():
    # First call checks which aspects are mentioned (multi_label=True)
    mention_labels = [ASPECT_DEFINITIONS[k]["mention_query"] for k in ASPECT_DEFINITIONS]
    mention_scores = {
        ASPECT_DEFINITIONS["price"]["mention_query"]: 0.88,
        ASPECT_DEFINITIONS["rooms"]["mention_query"]: 0.82,
        ASPECT_DEFINITIONS["service"]["mention_query"]: 0.15,
        ASPECT_DEFINITIONS["food"]["mention_query"]: 0.10,
    }
    ordered_labels = mention_labels
    ordered_scores = [mention_scores[lbl] for lbl in ordered_labels]

    stub_zsc = FakeZeroShotClassifier(
        [
            {
                "sequence": "Phòng đẹp nhưng giá hơi cao.",
                "labels": ordered_labels,
                "scores": ordered_scores,
            },
            # Polarity for price
            {
                "sequence": "Phòng đẹp nhưng giá hơi cao.",
                "labels": ["Negative", "Neutral", "Positive"],
                "scores": [0.85, 0.10, 0.05],
            },
            # Polarity for rooms
            {
                "sequence": "Phòng đẹp nhưng giá hơi cao.",
                "labels": ["Positive", "Neutral", "Negative"],
                "scores": [0.90, 0.07, 0.03],
            },
        ]
    )

    results = analyze_aspect_sentiment("Phòng đẹp nhưng giá hơi cao.", stub_zsc)
    by_key = {item["aspect"]: item for item in results}

    assert by_key["price"]["mentioned"] is True
    assert by_key["price"]["sentiment"] == "Negative"
    assert by_key["price"]["sentiment_score"] == pytest.approx(0.85)

    assert by_key["rooms"]["mentioned"] is True
    assert by_key["rooms"]["sentiment"] == "Positive"

    assert by_key["service"]["mentioned"] is False
    assert by_key["service"]["sentiment"] == "Not mentioned"
    assert by_key["food"]["mentioned"] is False
    assert by_key["food"]["sentiment"] == "Not mentioned"


def test_detect_topics_filters_by_threshold_and_sorts_descending():
    stub_zsc = FakeZeroShotClassifier(
        [
            {
                "sequence": "Buffet sáng ngon, gần sân bay.",
                "labels": [
                    "Food & Dining",
                    "Transportation & Location",
                    "Customer Service",
                    "Pricing & Value",
                ],
                "scores": [0.89, 0.62, 0.20, 0.11],
            }
        ]
    )

    topics = detect_topics("Buffet sáng ngon, gần sân bay.", stub_zsc, score_threshold=0.35)

    assert len(topics) == 2
    assert topics[0]["topic"] == "Food & Dining"
    assert topics[1]["topic"] == "Transportation & Location"


def test_classify_intent_and_extract_entities():
    stub_zsc = FakeZeroShotClassifier(
        [
            {
                "sequence": "Đặt phòng ở Đà Nẵng ngày mai",
                "labels": ["Book Hotel or Room", "Ask Price or Budget"],
                "scores": [0.87, 0.13],
            }
        ]
    )
    # Deliberately out of order & numpy-like float/int simulation
    stub_ner = FakeNerPipeline(
        [
            {"entity_group": "DATE", "word": "ngày mai", "score": 0.91, "start": 20, "end": 28},
            {"entity_group": "LOC", "word": "Đà Nẵng", "score": 0.98, "start": 12, "end": 19},
        ]
    )

    result = analyze_request("Đặt phòng ở Đà Nẵng ngày mai", stub_zsc, stub_ner)

    assert result["intent"]["label"] == "Book Hotel or Room"
    assert result["intent"]["score"] == pytest.approx(0.87)
    assert [e["word"] for e in result["entities"]] == ["Đà Nẵng", "ngày mai"]
    assert all(isinstance(e["score"], float) for e in result["entities"])
    assert all(isinstance(e["start"], int) for e in result["entities"])
    assert len(stub_ner.calls) == 1


@pytest.mark.integration
def test_real_models_bilingual_smoke():
    """End-to-end verification with real local Hugging Face CPU models."""
    zsc = load_zero_shot_pipeline()
    ner = load_ner_pipeline()

    vi_review = (
        "Phòng khách sạn rất sạch sẽ và thoáng mát, đồ ăn sáng ngon miệng, "
        "nhưng giá hơi đắt so với mặt bằng chung."
    )
    review_out = analyze_review(vi_review, zsc)
    assert review_out["overall_sentiment"]["label"] in SENTIMENT_LABELS
    assert len(review_out["aspects"]) == 4
    assert len(review_out["topics"]) >= 1

    en_request = "I want to book a hotel in Da Nang near My Khe Beach for Hilton guests."
    req_out = analyze_request(en_request, zsc, ner)
    assert req_out["intent"]["label"] == "Book Hotel or Room"
    assert len(req_out["entities"]) >= 1

    # Review Focus: long multi-paragraph text (>512 tokens) must not crash
    long_review = (vi_review + " ") * 80
    long_out = analyze_review(long_review, zsc)
    assert long_out["overall_sentiment"]["label"] in SENTIMENT_LABELS
    long_entities = extract_entities(long_review, ner)
    assert isinstance(long_entities, list)


def test_render_highlighted_entities_escapes_html_safely():
    from app import render_highlighted_entities

    raw_text = "Book <script>alert(1)</script> at Hilton Hanoi"
    entities = [{"entity_group": "ORG", "word": "Hilton Hanoi", "score": 0.95, "start": 34, "end": 46}]
    rendered = render_highlighted_entities(raw_text, entities)

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "Hilton Hanoi" in rendered
    assert "Tổ chức" in rendered

