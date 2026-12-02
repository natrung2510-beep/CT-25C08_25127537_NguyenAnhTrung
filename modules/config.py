"""Model identifiers, label definitions, and bilingual sample presets."""

ZERO_SHOT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL_ID = "Davlan/bert-base-multilingual-cased-ner-hrl"

SENTIMENT_LABELS = ["Positive", "Neutral", "Negative"]

ASPECT_DEFINITIONS = {
    "price": {
        "display_name": "Price / Giá cả",
        "aspect_phrase": "price and value for money",
        "mention_query": "price, cost, or value for money",
    },
    "service": {
        "display_name": "Service / Dịch vụ",
        "aspect_phrase": "customer service and staff attitude",
        "mention_query": "customer service, hospitality, or staff behavior",
    },
    "rooms": {
        "display_name": "Rooms / Phòng ốc",
        "aspect_phrase": "hotel rooms, cleanliness, and facilities",
        "mention_query": "hotel room quality, cleanliness, bed, or facilities",
    },
    "food": {
        "display_name": "Food / Đồ ăn",
        "aspect_phrase": "food, breakfast, and dining quality",
        "mention_query": "food, breakfast, restaurant, or dining experience",
    },
}

TOPIC_LABELS = [
    "Accommodation & Rooms",
    "Food & Dining",
    "Pricing & Value",
    "Customer Service",
    "Transportation & Location",
    "Attractions & Activities",
]

INTENT_LABELS = [
    "Book Hotel or Room",
    "Ask Price or Budget",
    "Find Restaurant or Food",
    "Plan Itinerary or Sightseeing",
    "Ask Transportation or Directions",
    "Complaint or Customer Support",
]

SAMPLE_REVIEWS = {
    "Tiếng Việt — Tích cực & góp ý giá": (
        "Khách sạn ngay trung tâm Đà Nẵng, phòng ốc sạch sẽ, rộng rãi và view biển rất đẹp. "
        "Nhân viên lễ tân nhiệt tình hỗ trợ nhận phòng sớm. Buffet sáng đa dạng, món ăn ngon, "
        "tuy nhiên giá phòng cuối tuần hơi cao so với mặt bằng chung."
    ),
    "Tiếng Việt — Phàn nàn dịch vụ": (
        "Đồ ăn ở nhà hàng tạm ổn nhưng nhân viên phục vụ quá chậm và thái độ thiếu thân thiện. "
        "Phòng hơi ồn và máy lạnh không mát lắm."
    ),
    "English — Mixed Resort Review": (
        "The resort rooms were spotless with a great ocean view, and the breakfast buffet had plenty "
        "of fresh local food. Staff at check-in were welcoming, though the spa and room rates felt overpriced."
    ),
}

SAMPLE_REQUESTS = {
    "Tiếng Việt — Đặt phòng khách sạn": (
        "Tìm giúp tôi khách sạn 4 sao gần biển Mỹ Khê ở Đà Nẵng cho 2 người từ ngày 15/12, "
        "ưu tiên phòng có ban công."
    ),
    "Tiếng Việt — Lịch trình & Ẩm thực": (
        "Gợi ý giúp mình quán ăn đặc sản ở Hội An và lịch trình tham quan Phố Cổ vào cuối tuần."
    ),
    "English — Hotel & Airport Request": (
        "I need to book a quiet room at Hilton Hanoi near Hoan Kiem Lake for Sarah Nguyen next Friday."
    ),
}
