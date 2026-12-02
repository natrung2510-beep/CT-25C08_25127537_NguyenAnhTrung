"""Local Hugging Face inference pipelines for MyTravelHelper."""

from typing import Any

from transformers import pipeline

from modules.config import (
    ASPECT_DEFINITIONS,
    INTENT_LABELS,
    NER_MODEL_ID,
    SENTIMENT_LABELS,
    TOPIC_LABELS,
    ZERO_SHOT_MODEL_ID,
)


def _validate_text(text: str) -> str:
    """Strip and validate non-empty text input."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must not be empty.")
    return text.strip()


def load_zero_shot_pipeline(model_id: str = ZERO_SHOT_MODEL_ID) -> Any:
    """Load the multilingual zero-shot classification pipeline on CPU."""
    return pipeline(
        task="zero-shot-classification",
        model=model_id,
        device=-1,
    )


def load_ner_pipeline(model_id: str = NER_MODEL_ID) -> Any:
    """Load the multilingual NER token-classification pipeline on CPU."""
    return pipeline(
        task="token-classification",
        model=model_id,
        aggregation_strategy="simple",
        device=-1,
    )


def analyze_overall_sentiment(text: str, classifier: Any) -> dict[str, Any]:
    """Classify overall sentiment (Positive / Neutral / Negative)."""
    clean_text = _validate_text(text)
    output = classifier(
        clean_text,
        candidate_labels=SENTIMENT_LABELS,
        hypothesis_template="The overall sentiment of this travel review is {}.",
        multi_label=False,
        truncation=True,
    )
    scores_map = {
        label: float(score) for label, score in zip(output["labels"], output["scores"])
    }
    return {
        "label": output["labels"][0],
        "score": float(output["scores"][0]),
        "scores": scores_map,
    }


def analyze_aspect_sentiment(
    text: str,
    classifier: Any,
    mention_threshold: float = 0.40,
) -> list[dict[str, Any]]:
    """Detect aspect mentions (price, service, rooms, food) and classify polarity."""
    clean_text = _validate_text(text)
    aspect_keys = list(ASPECT_DEFINITIONS.keys())
    mention_queries = [ASPECT_DEFINITIONS[k]["mention_query"] for k in aspect_keys]
    query_to_key = {
        ASPECT_DEFINITIONS[k]["mention_query"]: k for k in aspect_keys
    }

    mention_output = classifier(
        clean_text,
        candidate_labels=mention_queries,
        hypothesis_template="This travel review specifically discusses {}.",
        multi_label=True,
        truncation=True,
    )
    mention_scores = {
        query_to_key[label]: float(score)
        for label, score in zip(mention_output["labels"], mention_output["scores"])
        if label in query_to_key
    }

    results: list[dict[str, Any]] = []
    for key in aspect_keys:
        meta = ASPECT_DEFINITIONS[key]
        mention_score = mention_scores.get(key, 0.0)
        if mention_score < mention_threshold:
            results.append(
                {
                    "aspect": key,
                    "display_name": meta["display_name"],
                    "mentioned": False,
                    "mention_score": mention_score,
                    "sentiment": "Not mentioned",
                    "sentiment_score": 0.0,
                }
            )
            continue

        polarity_output = classifier(
            clean_text,
            candidate_labels=SENTIMENT_LABELS,
            hypothesis_template=(
                f"Regarding {meta['aspect_phrase']}, the sentiment in this review is {{}}."
            ),
            multi_label=False,
            truncation=True,
        )
        results.append(
            {
                "aspect": key,
                "display_name": meta["display_name"],
                "mentioned": True,
                "mention_score": mention_score,
                "sentiment": polarity_output["labels"][0],
                "sentiment_score": float(polarity_output["scores"][0]),
            }
        )
    return results


def detect_topics(
    text: str,
    classifier: Any,
    score_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Detect one or more travel topics discussed in a review."""
    clean_text = _validate_text(text)
    output = classifier(
        clean_text,
        candidate_labels=TOPIC_LABELS,
        hypothesis_template="This travel review is about {}.",
        multi_label=True,
        truncation=True,
    )
    topics = [
        {"topic": label, "score": float(score)}
        for label, score in zip(output["labels"], output["scores"])
        if float(score) >= score_threshold
    ]
    topics.sort(key=lambda item: item["score"], reverse=True)
    return topics


def analyze_review(text: str, classifier: Any) -> dict[str, Any]:
    """Run full review analysis: overall sentiment, aspect-based sentiment, and topics."""
    clean_text = _validate_text(text)
    return {
        "text": clean_text,
        "overall_sentiment": analyze_overall_sentiment(clean_text, classifier),
        "aspects": analyze_aspect_sentiment(clean_text, classifier),
        "topics": detect_topics(clean_text, classifier),
    }


def classify_intent(text: str, classifier: Any) -> dict[str, Any]:
    """Classify the primary user intent from a travel request."""
    clean_text = _validate_text(text)
    output = classifier(
        clean_text,
        candidate_labels=INTENT_LABELS,
        hypothesis_template="The user wants to {}.",
        multi_label=False,
        truncation=True,
    )
    ranked = [
        {"intent": label, "score": float(score)}
        for label, score in zip(output["labels"], output["scores"])
    ]
    return {
        "label": ranked[0]["intent"],
        "score": ranked[0]["score"],
        "ranked": ranked,
    }


def extract_entities(text: str, ner_pipe: Any) -> list[dict[str, Any]]:
    """Extract named entities using the multilingual NER pipeline."""
    clean_text = _validate_text(text)
    raw_entities = ner_pipe(clean_text)
    normalized: list[dict[str, Any]] = []
    for ent in raw_entities:
        label = ent.get("entity_group") or ent.get("entity") or "ENTITY"
        word = str(ent.get("word", "")).strip()
        if not word:
            continue
        normalized.append(
            {
                "entity_group": str(label),
                "word": word,
                "score": float(ent.get("score", 0.0)),
                "start": int(ent.get("start", 0)),
                "end": int(ent.get("end", 0)),
            }
        )
    normalized.sort(key=lambda item: item["start"])
    return normalized


def analyze_request(text: str, classifier: Any, ner_pipe: Any) -> dict[str, Any]:
    """Run full request analysis: intent classification and named entity extraction."""
    clean_text = _validate_text(text)
    return {
        "text": clean_text,
        "intent": classify_intent(clean_text, classifier),
        "entities": extract_entities(clean_text, ner_pipe),
    }
