"""MyTravelHelper — Trợ lý phân tích văn bản du lịch thông minh."""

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
    page_title="MyTravelHelper — Trợ lý Du lịch",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #16202A;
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
    font-size: 0.72rem;
    padding: 0.05rem 0.36rem;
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

SENTIMENT_VI = {
    "Positive": "Tích cực",
    "Neutral": "Trung tính",
    "Negative": "Tiêu cực",
    "Not mentioned": "Chưa đề cập",
}

ASPECT_VI = {
    "price": "Giá cả",
    "service": "Dịch vụ",
    "rooms": "Phòng ốc",
    "food": "Ẩm thực",
}

TOPIC_VI = {
    "Accommodation & Rooms": "Lưu trú & Phòng ốc",
    "Food & Dining": "Ẩm thực & Nhà hàng",
    "Pricing & Value": "Giá cả & Chi phí",
    "Customer Service": "Chất lượng phục vụ",
    "Transportation & Location": "Di chuyển & Vị trí",
    "Attractions & Activities": "Tham quan & Trải nghiệm",
}

INTENT_VI = {
    "Book Hotel or Room": "Đặt phòng hoặc lưu trú",
    "Ask Price or Budget": "Hỏi giá cả hoặc ngân sách",
    "Find Restaurant or Food": "Tìm quán ăn hoặc ẩm thực",
    "Plan Itinerary or Sightseeing": "Lên lịch trình hoặc tham quan",
    "Ask Transportation or Directions": "Hỏi đường đi hoặc phương tiện",
    "Complaint or Customer Support": "Phản ánh hoặc cần hỗ trợ",
}

ENTITY_VI = {
    "LOC": "Địa điểm",
    "ORG": "Tổ chức",
    "PER": "Tên người",
    "DATE": "Thời gian",
}

ENTITY_COLORS = {
    "LOC": ("#CCFBF1", "#0F766E"),
    "ORG": ("#FFEDD5", "#C2410C"),
    "PER": ("#E0E7FF", "#3730A3"),
    "DATE": ("#FEF3C7", "#B45309"),
}

REVIEW_PRESET_LABELS = {
    "Tiếng Việt — Tích cực & góp ý giá": "Mẫu đánh giá tích cực",
    "Tiếng Việt — Phàn nàn dịch vụ": "Mẫu đánh giá chưa hài lòng",
    "English — Mixed Resort Review": "Mẫu đánh giá tiếng Anh",
}

REQUEST_PRESET_LABELS = {
    "Tiếng Việt — Đặt phòng khách sạn": "Mẫu đặt phòng khách sạn",
    "Tiếng Việt — Lịch trình & Ẩm thực": "Mẫu hỏi lịch trình & ẩm thực",
    "English — Hotel & Airport Request": "Mẫu yêu cầu tiếng Anh",
}


@st.cache_resource(show_spinner="Đang khởi động hệ thống phân tích...")
def get_zero_shot_model() -> Any:
    """Cache the multilingual zero-shot classifier across reruns."""
    return load_zero_shot_pipeline(ZERO_SHOT_MODEL_ID)


@st.cache_resource(show_spinner="Đang chuẩn bị bộ nhận diện thông tin...")
def get_ner_model() -> Any:
    """Cache the multilingual NER pipeline across reruns."""
    return load_ner_pipeline(NER_MODEL_ID)


def render_highlighted_entities(text: str, entities: list[dict[str, Any]]) -> str:
    """Build safe HTML with inline highlighted entity spans in Vietnamese."""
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

        raw_label = ent["entity_group"]
        vi_label = ENTITY_VI.get(raw_label, "Thông tin")
        bg_color, fg_color = ENTITY_COLORS.get(raw_label, ("#E2E8F0", "#334155"))
        span_text = html.escape(text[start:end])
        parts.append(
            f'<span class="entity-chip" style="background:{bg_color};color:{fg_color};">'
            f'{span_text}<span class="entity-tag">{html.escape(vi_label)}</span>'
            f"</span>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return f'<div class="entity-box">{"".join(parts)}</div>'


def render_sidebar() -> None:
    """Render user-friendly guide in the sidebar without technical jargon."""
    with st.sidebar:
        st.subheader("Hướng dẫn sử dụng")
        st.markdown(
            """
            <div class="desk-card">
                <div style="font-weight:600;margin-bottom:0.3rem;">Phân tích đánh giá</div>
                <div style="font-size:0.86rem;color:#52606D;">
                    Đánh giá mức độ hài lòng chung, từng khía cạnh dịch vụ và các chủ đề nổi bật trong bài nhận xét.
                </div>
            </div>
            <div class="desk-card">
                <div style="font-weight:600;margin-bottom:0.3rem;">Phân tích yêu cầu</div>
                <div style="font-size:0.86rem;color:#52606D;">
                    Nhận diện nhu cầu chính của du khách và trích xuất các thông tin quan trọng như địa điểm, tổ chức, thời gian.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "Hỗ trợ nội dung tiếng Việt và tiếng Anh. Lần phân tích đầu tiên có thể mất vài giây để khởi động."
        )


def render_review_tab() -> None:
    """Render Tab 1: Review Analyzer in natural Vietnamese."""
    st.subheader("Phân tích đánh giá du lịch")
    st.caption(
        "Nhập đánh giá khách sạn, nhà hàng hoặc điểm đến để xem sắc thái tổng thể, "
        "cảm nhận theo từng khía cạnh và các chủ đề được nhắc tới."
    )

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = next(iter(SAMPLE_REVIEWS.values()))

    preset_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (raw_key, sample_text) in zip(preset_cols, SAMPLE_REVIEWS.items()):
        btn_label = REVIEW_PRESET_LABELS.get(raw_key, raw_key)
        with col:
            if st.button(btn_label, key=f"rev_preset_{raw_key}", width="stretch"):
                st.session_state["review_input"] = sample_text

    review_text = st.text_area(
        "Nội dung đánh giá",
        key="review_input",
        height=135,
        placeholder="Ví dụ: Phòng sạch sẽ, đồ ăn sáng ngon nhưng giá phòng cuối tuần hơi cao...",
    )

    if st.button("Phân tích đánh giá", type="primary", key="run_review_btn"):
        if not review_text.strip():
            st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
            return

        with st.spinner("Đang phân tích đánh giá..."):
            zsc = get_zero_shot_model()
            result = analyze_review(review_text, zsc)

        overall = result["overall_sentiment"]
        badge_cls = SENTIMENT_CLASS.get(overall["label"], "badge-muted")
        overall_vi = SENTIMENT_VI.get(overall["label"], overall["label"])

        st.markdown("### 1. Sắc thái tổng quan")
        ov_col1, ov_col2 = st.columns([1.2, 2])
        with ov_col1:
            st.markdown(
                f"""
                <div class="desk-card">
                    <div style="font-size:0.85rem;color:#52606D;margin-bottom:0.4rem;">Kết luận chung</div>
                    <span class="badge {badge_cls}" style="font-size:1rem;">{overall_vi}</span>
                    <div style="margin-top:0.55rem;font-size:0.88rem;color:#485664;">
                        Độ tin cậy: {overall['score']:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ov_col2:
            scores_df = pd.DataFrame(
                [
                    {
                        "Sắc thái": SENTIMENT_VI.get(lbl, lbl),
                        "Xác suất": round(float(sc), 4),
                    }
                    for lbl, sc in overall["scores"].items()
                ]
            )
            st.dataframe(
                scores_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Xác suất": st.column_config.ProgressColumn(
                        "Mức độ phù hợp", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )

        st.markdown("### 2. Đánh giá theo khía cạnh")
        aspect_cols = st.columns(2)
        for idx, asp in enumerate(result["aspects"]):
            with aspect_cols[idx % 2]:
                asp_cls = SENTIMENT_CLASS.get(asp["sentiment"], "badge-muted")
                asp_name = ASPECT_VI.get(asp["aspect"], asp["display_name"])
                asp_sent_vi = SENTIMENT_VI.get(asp["sentiment"], asp["sentiment"])
                detail = (
                    f"Độ tin cậy: {asp['sentiment_score']:.1%}"
                    if asp["mentioned"]
                    else "Nội dung đánh giá chưa đề cập rõ khía cạnh này"
                )
                st.markdown(
                    f"""
                    <div class="desk-card">
                        <div class="aspect-title">{asp_name}</div>
                        <span class="badge {asp_cls}">{asp_sent_vi}</span>
                        <div style="font-size:0.82rem;color:#52606D;margin-top:0.45rem;">{detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### 3. Chủ đề nổi bật")
        topics = result["topics"]
        if not topics:
            st.info("Chưa phát hiện chủ đề nổi bật rõ rệt trong đoạn văn bản này.")
        else:
            topic_df = pd.DataFrame(
                [
                    {
                        "Chủ đề": TOPIC_VI.get(t["topic"], t["topic"]),
                        "Độ phù hợp": round(float(t["score"]), 4),
                    }
                    for t in topics
                ]
            )
            st.dataframe(
                topic_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Độ phù hợp": st.column_config.ProgressColumn(
                        "Mức độ phù hợp", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )


def render_request_tab() -> None:
    """Render Tab 2: Request Assistant in natural Vietnamese."""
    st.subheader("Phân tích yêu cầu du lịch")
    st.caption(
        "Nhập câu hỏi hoặc nhu cầu đặt dịch vụ để nhận diện ý định chính "
        "và các thông tin quan trọng có trong câu."
    )

    if "request_input" not in st.session_state:
        st.session_state["request_input"] = next(iter(SAMPLE_REQUESTS.values()))

    preset_cols = st.columns(len(SAMPLE_REQUESTS))
    for col, (raw_key, sample_text) in zip(preset_cols, SAMPLE_REQUESTS.items()):
        btn_label = REQUEST_PRESET_LABELS.get(raw_key, raw_key)
        with col:
            if st.button(btn_label, key=f"req_preset_{raw_key}", width="stretch"):
                st.session_state["request_input"] = sample_text

    request_text = st.text_area(
        "Nội dung yêu cầu",
        key="request_input",
        height=120,
        placeholder="Ví dụ: Tìm khách sạn gần biển Mỹ Khê ở Đà Nẵng cho 2 người...",
    )

    if st.button("Phân tích yêu cầu", type="primary", key="run_request_btn"):
        if not request_text.strip():
            st.warning("Vui lòng nhập yêu cầu trước khi phân tích.")
            return

        with st.spinner("Đang phân tích yêu cầu..."):
            zsc = get_zero_shot_model()
            ner = get_ner_model()
            result = analyze_request(request_text, zsc, ner)

        intent = result["intent"]
        intent_vi = INTENT_VI.get(intent["label"], intent["label"])
        st.markdown("### 1. Ý định chính của yêu cầu")
        in_col1, in_col2 = st.columns([1.2, 2])
        with in_col1:
            st.markdown(
                f"""
                <div class="desk-card">
                    <div style="font-size:0.85rem;color:#52606D;margin-bottom:0.35rem;">Nhu cầu dự đoán</div>
                    <div style="font-size:1.15rem;font-weight:700;color:#0F766E;">{intent_vi}</div>
                    <div style="margin-top:0.5rem;font-size:0.88rem;color:#485664;">
                        Độ tin cậy: {intent['score']:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with in_col2:
            intent_df = pd.DataFrame(
                [
                    {
                        "Nhu cầu": INTENT_VI.get(item["intent"], item["intent"]),
                        "Xác suất": round(float(item["score"]), 4),
                    }
                    for item in intent["ranked"]
                ]
            )
            st.dataframe(
                intent_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Xác suất": st.column_config.ProgressColumn(
                        "Mức độ phù hợp", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )

        st.markdown("### 2. Thông tin quan trọng được nhận diện")
        entities = result["entities"]
        st.markdown(
            render_highlighted_entities(result["text"], entities),
            unsafe_allow_html=True,
        )
        if not entities:
            st.info("Chưa ghi nhận tên địa điểm, tổ chức hoặc tên riêng nổi bật trong câu này.")
        else:
            ent_df = pd.DataFrame(
                [
                    {
                        "Thông tin": e["word"],
                        "Phân loại": ENTITY_VI.get(e["entity_group"], "Thông tin"),
                        "Độ tin cậy": round(float(e["score"]), 4),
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
                Trợ lý phân tích đánh giá và yêu cầu du lịch thông minh, hỗ trợ tiếng Việt và tiếng Anh.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sidebar()

    tab_review, tab_request = st.tabs(
        ["Phân tích đánh giá", "Phân tích yêu cầu"]
    )
    with tab_review:
        render_review_tab()
    with tab_request:
        render_request_tab()


if __name__ == "__main__":
    main()
