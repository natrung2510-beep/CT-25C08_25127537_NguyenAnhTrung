"""MyTravelHelper — Bilingual Travel Text Intelligence with Local Hugging Face & Streamlit."""

import html
from typing import Any

import pandas as pd
import streamlit as st

from modules.config import (
    NER_MODEL_ID,
    SAMPLE_REQUESTS,
    SAMPLE_REVIEWS,
    ZERO_SHOT_MODEL_ID,
)
from modules.nlp_pipeline import (
    analyze_request,
    analyze_review,
    load_ner_pipeline,
    load_zero_shot_pipeline,
)

st.set_page_config(
    page_title="MyTravelHelper — Travel NLP Assistant",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #16202A;
}

code, pre, .mono-tag {
    font-family: 'JetBrains Mono', monospace;
}

.hero-banner {
    background: #FFFFFF;
    border: 1px solid #E5E0D8;
    border-left: 5px solid #0F766E;
    border-radius: 10px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.25rem;
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #16202A;
    margin: 0 0 0.35rem 0;
}

.hero-subtitle {
    font-size: 0.98rem;
    line-height: 1.55;
    color: #485664;
    margin: 0;
}

.desk-card {
    background: #FFFFFF;
    border: 1px solid #E5E0D8;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
}

.aspect-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #16202A;
    margin-bottom: 0.45rem;
}

.badge {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}

.badge-positive { background: #ECFDF5; color: #15803D; border: 1px solid #BBF7D0; }
.badge-neutral  { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.badge-negative { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.badge-muted    { background: #F1F5F9; color: #64748B; border: 1px solid #E2E8F0; }

.entity-box {
    background: #FFFFFF;
    border: 1px solid #E5E0D8;
    border-radius: 10px;
    padding: 1.1rem 1.25rem;
    line-height: 2.0;
    font-size: 1.02rem;
}

.entity-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.12rem 0.48rem;
    border-radius: 6px;
    font-weight: 600;
    margin: 0 0.12rem;
}

.entity-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.05rem 0.32rem;
    border-radius: 4px;
    background: rgba(22, 32, 42, 0.10);
}
</style>
"""

SENTIMENT_CLASS = {
    "Positive": "badge-positive",
    "Neutral": "badge-neutral",
    "Negative": "badge-negative",
    "Not mentioned": "badge-muted",
}

ENTITY_COLORS = {
    "LOC": ("#CCFBF1", "#0F766E"),
    "ORG": ("#FFEDD5", "#C2410C"),
    "PER": ("#E0E7FF", "#3730A3"),
    "DATE": ("#FEF3C7", "#B45309"),
}


@st.cache_resource(show_spinner="Đang tải model Zero-Shot (mDeBERTa-v3-base)...")
def get_zero_shot_model() -> Any:
    """Cache the multilingual zero-shot classifier across reruns."""
    return load_zero_shot_pipeline(ZERO_SHOT_MODEL_ID)


@st.cache_resource(show_spinner="Đang tải model Multilingual NER...")
def get_ner_model() -> Any:
    """Cache the multilingual NER pipeline across reruns."""
    return load_ner_pipeline(NER_MODEL_ID)


def render_highlighted_entities(text: str, entities: list[dict[str, Any]]) -> str:
    """Build safe HTML with inline highlighted entity spans."""
    if not entities:
        return f'<div class="entity-box">{html.escape(text)}</div>'

    parts: list[str] = []
    cursor = 0
    for ent in entities:
        start = max(0, int(ent["start"]))
        end = min(len(text), int(ent["end"]))
        if start < cursor or start >= end:
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))

        label = ent["entity_group"]
        bg_color, fg_color = ENTITY_COLORS.get(label, ("#E2E8F0", "#334155"))
        span_text = html.escape(text[start:end])
        parts.append(
            f'<span class="entity-chip" style="background:{bg_color};color:{fg_color};">'
            f'{span_text}<span class="entity-tag">{html.escape(label)}</span>'
            f"</span>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return f'<div class="entity-box">{"".join(parts)}</div>'


def render_sidebar() -> None:
    """Render model inventory and runtime context in the sidebar."""
    with st.sidebar:
        st.subheader("Cấu hình mô hình (CPU Local)")
        st.caption(
            "Ứng dụng sử dụng 2 mô hình công khai từ Hugging Face chạy hoàn toàn "
            "trên CPU và được cache bằng `@st.cache_resource` để tối ưu RAM (< 2.7 GB)."
        )
        st.markdown(
            f"""
            <div class="desk-card">
                <div style="font-weight:600;margin-bottom:0.25rem;">1. Zero-Shot Classification</div>
                <div class="mono-tag" style="font-size:0.78rem;color:#0F766E;word-break:break-all;">{ZERO_SHOT_MODEL_ID}</div>
                <div style="font-size:0.84rem;color:#52606D;margin-top:0.35rem;">
                    Sentiment tổng quan, Aspect Sentiment, Topic Detection & Intent Classification.
                </div>
            </div>
            <div class="desk-card">
                <div style="font-weight:600;margin-bottom:0.25rem;">2. Multilingual NER</div>
                <div class="mono-tag" style="font-size:0.78rem;color:#C2410C;word-break:break-all;">{NER_MODEL_ID}</div>
                <div style="font-size:0.84rem;color:#52606D;margin-top:0.35rem;">
                    Trích xuất thực thể (Địa điểm, Tổ chức, Tên người, Thời gian).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "Lần chạy đầu tiên cần vài phút để tải trọng số mô hình vào bộ nhớ đệm; "
            "các lần truy vấn tiếp theo phản hồi gần như tức thì."
        )


def render_review_tab() -> None:
    """Render Tab 1: Review Analyzer (Overall Sentiment, ABSA, Topics)."""
    st.subheader("Phân tích đánh giá du lịch (Review Analyzer)")
    st.caption(
        "Nhập đánh giá khách sạn, nhà hàng hoặc điểm đến (tiếng Việt hoặc tiếng Anh) "
        "để phân tích sắc thái tổng thể, cảm xúc theo khía cạnh và chủ đề."
    )

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = next(iter(SAMPLE_REVIEWS.values()))

    preset_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (label, sample_text) in zip(preset_cols, SAMPLE_REVIEWS.items()):
        with col:
            if st.button(label, key=f"rev_preset_{label}", width="stretch"):
                st.session_state["review_input"] = sample_text

    review_text = st.text_area(
        "Nội dung đánh giá:",
        key="review_input",
        height=135,
        placeholder="Ví dụ: Phòng sạch sẽ, đồ ăn sáng ngon nhưng giá phòng cuối tuần hơi cao...",
    )

    if st.button("Phân tích Review", type="primary", key="run_review_btn"):
        if not review_text.strip():
            st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
            return

        with st.spinner("Đang phân tích đánh giá bằng mDeBERTa-v3..."):
            zsc = get_zero_shot_model()
            result = analyze_review(review_text, zsc)

        overall = result["overall_sentiment"]
        badge_cls = SENTIMENT_CLASS.get(overall["label"], "badge-muted")

        st.markdown("### 1. Sắc thái tổng quan (Overall Sentiment)")
        ov_col1, ov_col2 = st.columns([1.2, 2])
        with ov_col1:
            st.markdown(
                f"""
                <div class="desk-card">
                    <div style="font-size:0.85rem;color:#52606D;margin-bottom:0.4rem;">Kết luận chung</div>
                    <span class="badge {badge_cls}" style="font-size:1rem;">{overall['label']}</span>
                    <div class="mono-tag" style="margin-top:0.55rem;font-size:0.88rem;">
                        Độ tin cậy: {overall['score']:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ov_col2:
            scores_df = pd.DataFrame(
                [
                    {"Sắc thái": lbl, "Xác suất": round(float(sc), 4)}
                    for lbl, sc in overall["scores"].items()
                ]
            )
            st.dataframe(
                scores_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Xác suất": st.column_config.ProgressColumn(
                        "Độ tin cậy", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )

        st.markdown("### 2. Phân tích theo khía cạnh (Aspect-Based Sentiment)")
        aspect_cols = st.columns(2)
        for idx, asp in enumerate(result["aspects"]):
            with aspect_cols[idx % 2]:
                asp_cls = SENTIMENT_CLASS.get(asp["sentiment"], "badge-muted")
                detail = (
                    f"Cảm xúc: {asp['sentiment_score']:.1%} · Độ liên quan: {asp['mention_score']:.1%}"
                    if asp["mentioned"]
                    else f"Không được đề cập rõ trong review (mức liên quan: {asp['mention_score']:.1%})"
                )
                st.markdown(
                    f"""
                    <div class="desk-card">
                        <div class="aspect-title">{asp['display_name']}</div>
                        <span class="badge {asp_cls}">{asp['sentiment']}</span>
                        <div style="font-size:0.82rem;color:#52606D;margin-top:0.45rem;">{detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### 3. Chủ đề được đề cập (Topic Detection)")
        topics = result["topics"]
        if not topics:
            st.info("Chưa phát hiện chủ đề nào vượt ngưỡng tin cậy mặc định (0.35).")
        else:
            topic_df = pd.DataFrame(
                [
                    {"Chủ đề": t["topic"], "Độ phù hợp": round(float(t["score"]), 4)}
                    for t in topics
                ]
            )
            st.dataframe(
                topic_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Độ phù hợp": st.column_config.ProgressColumn(
                        "Độ phù hợp", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )


def render_request_tab() -> None:
    """Render Tab 2: Request Assistant (Intent Classification & NER)."""
    st.subheader("Phân tích yêu cầu du lịch (Request Assistant)")
    st.caption(
        "Nhập câu hỏi hoặc yêu cầu đặt dịch vụ (tiếng Việt hoặc tiếng Anh) "
        "để phân loại ý định (Intent) và trích xuất thực thể (NER)."
    )

    if "request_input" not in st.session_state:
        st.session_state["request_input"] = next(iter(SAMPLE_REQUESTS.values()))

    preset_cols = st.columns(len(SAMPLE_REQUESTS))
    for col, (label, sample_text) in zip(preset_cols, SAMPLE_REQUESTS.items()):
        with col:
            if st.button(label, key=f"req_preset_{label}", width="stretch"):
                st.session_state["request_input"] = sample_text

    request_text = st.text_area(
        "Nội dung yêu cầu của người dùng:",
        key="request_input",
        height=120,
        placeholder="Ví dụ: Tìm khách sạn gần biển Mỹ Khê ở Đà Nẵng cho 2 người...",
    )

    if st.button("Phân tích Yêu cầu", type="primary", key="run_request_btn"):
        if not request_text.strip():
            st.warning("Vui lòng nhập yêu cầu trước khi phân tích.")
            return

        with st.spinner("Đang phân loại ý định và trích xuất thực thể..."):
            zsc = get_zero_shot_model()
            ner = get_ner_model()
            result = analyze_request(request_text, zsc, ner)

        intent = result["intent"]
        st.markdown("### 1. Phân loại ý định (Intent Classification)")
        in_col1, in_col2 = st.columns([1.2, 2])
        with in_col1:
            st.markdown(
                f"""
                <div class="desk-card">
                    <div style="font-size:0.85rem;color:#52606D;margin-bottom:0.35rem;">Ý định chính</div>
                    <div style="font-size:1.15rem;font-weight:700;color:#0F766E;">{intent['label']}</div>
                    <div class="mono-tag" style="margin-top:0.5rem;font-size:0.88rem;">
                        Độ tin cậy: {intent['score']:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with in_col2:
            intent_df = pd.DataFrame(
                [
                    {"Ý định": item["intent"], "Xác suất": round(float(item["score"]), 4)}
                    for item in intent["ranked"]
                ]
            )
            st.dataframe(
                intent_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Xác suất": st.column_config.ProgressColumn(
                        "Độ tin cậy", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )

        st.markdown("### 2. Trích xuất thực thể (Named Entity Recognition)")
        entities = result["entities"]
        st.markdown(
            render_highlighted_entities(result["text"], entities),
            unsafe_allow_html=True,
        )
        if not entities:
            st.info(
                "Mô hình NER không ghi nhận thực thể tên riêng chuẩn (LOC/ORG/PER/DATE) trong câu này."
            )
        else:
            ent_df = pd.DataFrame(
                [
                    {
                        "Thực thể": e["word"],
                        "Loại nhãn": e["entity_group"],
                        "Độ tin cậy": round(float(e["score"]), 4),
                        "Vị trí": f"{e['start']}..{e['end']}",
                    }
                    for e in entities
                ]
            )
            st.dataframe(ent_df, hide_index=True, width="stretch")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">MyTravelHelper</h1>
            <p class="hero-subtitle">
                Trợ lý phân tích văn bản du lịch song ngữ Việt – Anh vận hành hoàn toàn cục bộ
                bằng Hugging Face Transformers trên CPU và giao diện Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sidebar()

    tab_review, tab_request = st.tabs(
        ["Phân tích Review", "Phân tích Yêu cầu"]
    )
    with tab_review:
        render_review_tab()
    with tab_request:
        render_request_tab()


if __name__ == "__main__":
    main()
