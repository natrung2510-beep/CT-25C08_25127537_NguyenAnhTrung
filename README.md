# MyTravelHelper

Trợ lý phân tích văn bản du lịch song ngữ (Việt – Anh) chạy cục bộ bằng **Hugging Face Transformers** trên CPU và giao diện **Streamlit**.

## Cấu trúc dự án

- `app.py`: Giao diện Streamlit gồm 2 tab (*Phân tích Review* & *Phân tích Yêu cầu*), tối ưu bộ nhớ bằng `@st.cache_resource`.
- `modules/config.py`: Cấu hình tên mô hình, bộ nhãn (Sentiment, Aspect, Topic, Intent) và dữ liệu mẫu song ngữ.
- `modules/nlp_pipeline.py`: Các hàm tải mô hình và xử lý Zero-Shot Classification & Multilingual NER.
- `MyTravelHelper.ipynb`: Notebook báo cáo quá trình thiết kế, tìm kiếm mô hình bằng `huggingface_hub`, thử nghiệm và kiểm chứng.
- `tests/test_nlp_pipeline.py`: Bộ kiểm thử đơn vị và kiểm thử tích hợp mô hình.
- `requirements.txt`: Danh sách thư viện tối giản (dùng `torch` CPU wheel cho Streamlit Community Cloud).

## Chạy cục bộ (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_nlp_pipeline.py -k "not integration" -v
.\.venv\Scripts\python.exe -m pytest tests/test_nlp_pipeline.py -m integration -v
```

## Deploy lên Streamlit Community Cloud

1. Đẩy toàn bộ mã nguồn lên GitHub repository công khai (không đẩy `.venv/` hay cache mô hình).
2. Truy cập [share.streamlit.io](https://share.streamlit.io/), chọn repository vừa tạo và đặt **Main file path** là `app.py`.
3. Chọn **Python 3.12** trong Advanced settings và bấm **Deploy**.
