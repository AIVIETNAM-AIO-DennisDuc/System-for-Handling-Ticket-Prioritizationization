# Hệ thống phân loại mức độ khẩn cấp của ticket hỗ trợ (ITSM)

## Giới thiệu

Dự án tự động hóa khâu **tiếp nhận và điều phối ticket hỗ trợ kỹ thuật** bằng NLP và Machine Learning. Với mỗi ticket, hệ thống:

1. Lọc spam và gộp ticket trùng.
2. Chạy song song hai model: phân loại **loại vấn đề** và **mức độ khẩn cấp**, kèm confidence score.
3. Gọi LLM bên ngoài khi model không đủ tự tin.
4. Áp dụng SLA rule để xác định priority (P1–P4), deadline và team xử lý.
5. Đưa ticket vào hàng đợi, ghi nhận phản hồi của nhân viên để train lại.

## Kiến trúc

<img width="8010" height="9360" alt="AI2027_Conquer_System_Pipeline_Final drawio" src="https://github.com/user-attachments/assets/848fd650-a877-45fb-acf8-fe3a52aa5fe5" />

## Công nghệ sử dụng

| Nhóm             | Công nghệ              |
| ---------------- | ---------------------- |
| Ngôn ngữ         | Python 3.10+           |
| Giao diện        | Streamlit              |
| Machine Learning | CatBoost, scikit-learn |
| Xử lý dữ liệu    | pandas                 |
| Lưu trữ          | SQLite                 |
| Kiểm thử         | pytest                 |

## Kiến trúc hệ thống

[Polaris Support Tickets v2](https://huggingface.co/datasets/VladislavMarinovich/polaris-support-tickets-v2): ticket hỗ trợ **mô phỏng**, tiếng Anh. Chi tiết xem [data/README.md](data/README.md).

## Model 1: Phân loại loại vấn đề (problem type)

- **Đầu vào:** nội dung ticket (`content`).
- **Đầu ra:** một trong 8 nhãn (`alerts`, `attribution`, `billing`, `connectors`, `dashboards`, `northstar`, `reports`, `users_workspace`) và confidence score.
- **Tiền xử lý:** chuyển chữ thường; che email, URL, số; bỏ dấu câu; loại ticket trùng trong tập train.

### Thuật toán baseline: Decision Tree

Dùng đặc trưng TF-IDF (1–2 từ). Đơn giản, train nhanh, làm mốc so sánh.

### Thuật toán chính: CatBoost

Gradient boosting, nhận trực tiếp văn bản qua `text_features`. Cấu hình: 500 vòng, learning rate 0.15, depth 6, cân bằng trọng số lớp.

### Kết quả trên tập test

| Thuật toán                      | Accuracy  | Macro-F1  | ECE (càng thấp càng tốt) | Macro-F1 khi xóa từ khóa |
| ------------------------------- | --------- | --------- | ------------------------ | ------------------------ |
| Decision Tree (baseline)        | 0.975     | 0.971     | 0.025                    | 0.521                    |
| **CatBoost (chính)**            | **0.996** | **0.995** | **0.005**                | 0.965                    |
| Logistic Regression (đối chứng) | 0.999     | 0.999     | 0.027                    | 0.984                    |

_Xóa từ khóa:_ bỏ các từ như `dashboard`, `billing`, `connector` khỏi ticket test để xem model có phụ thuộc vào từ khóa không.

### Kết luận

**Sử dụng CatBoost** cho hệ thống:

- Tốt hơn baseline ở cả bốn chỉ số, và bền hơn rõ rệt khi thiếu từ khóa.
- Confidence sát với độ chính xác thực tế (ECE thấp nhất), phù hợp để quyết định khi nào gọi LLM.

**Hạn chế:** Logistic Regression có Accuracy và Macro-F1 cao hơn CatBoost một chút. Điểm số cao một phần do dữ liệu mô phỏng khá dễ, nên kết quả trên ticket thật có thể thấp hơn.

## Model 2: Phân loại mức độ khẩn cấp (urgent level)

- **Đầu vào** là nội dung tiếng Anh của ticket trong cột `content`.
- **Đầu ra** gồm điểm tin cậy và một trong bốn nhãn `critical`, `high`, `medium`, `low`. Luật SLA chuyển các nhãn này thành P1–P4.
- **Chuẩn bị dữ liệu** gồm lọc ticket trống, chuẩn hóa nội dung để nhận diện bản sao và loại các bản sao hoặc sự cố lặp qua các tập theo thời gian. TF-IDF được fit trên tập train.

### Thuật toán baseline: Logistic Regression (Sprint 2)

Dùng TF-IDF theo từ đơn và cụm hai từ, với `C=1.0` và `class_weight="balanced"`.

### Thuật toán chính: Logistic Regression (Sprint 3)

Kết hợp TF-IDF theo từ đơn, cụm hai từ và cụm 3–5 ký tự trong từ. Lọc đặc trưng hiếm và dùng `sublinear_tf=True` để giảm ảnh hưởng của từ lặp. Giảm `C` xuống `0.25` để tăng regularization. Model và TF-IDF nằm trong cùng pipeline [priority_pipeline.pkl](models/urgency/priority_pipeline.pkl).

### Kết quả trên tập test

| Thuật toán | Macro-F1 trên test Polaris | Recall `critical` trên test | Macro-F1 khi giữ riêng chủ đề |
| --- | ---: | ---: | ---: |
| Logistic Regression Sprint 2 (baseline) | 0.9860 | 23/24 (95.8%) | 0.6256 |
| **Logistic Regression Sprint 3 (chính)** | 0.9770 | 23/24 (95.8%) | **0.6589** |
| Linear SVM Sprint 3 (đối chứng) | **0.9935** | 23/24 (95.8%) | 0.6222 |
| Random Forest Sprint 3 (đối chứng) | 0.9697 | 21/24 (87.5%) | 0.5937 |

Các cấu hình được chấm trên cùng 2.286 ticket test Polaris sau khi lọc trùng. Linear SVM dùng TF-IDF theo từ và ký tự, `C=0.75` và hiệu chỉnh sigmoid. Random Forest dùng TF-IDF theo từ, giới hạn độ sâu 64 và ít nhất hai mẫu mỗi lá.

*Giữ riêng chủ đề* nghĩa là huấn luyện lại từng cấu hình với hai chủ đề `dashboards` và `alerts` được giữ ngoài tập train, rồi chấm trên các ticket thuộc hai chủ đề đó.

### Kết luận

**Sử dụng Logistic Regression Sprint 3** cho hệ thống.

- Cấu hình này có Macro-F1 cao nhất trong phép thử giữ riêng chủ đề và đạt điểm trung bình cao nhất trên hai phép kiểm định dùng để chọn mô hình.
- Linear SVM đạt Macro-F1 cao nhất trên test Polaris theo thời gian. Logistic Regression giữ recall `critical` ở 23/24 và giảm Macro-F1 từ 0.9860 xuống 0.9770 so với baseline.

**Hạn chế.** Cả ba mô hình Sprint 3 bỏ sót 10/10 ca có nhãn kỳ vọng `critical` trong bộ 20 ticket tiếng Anh tự viết ngoài Polaris. Kết quả trên test Polaris phản ánh hiệu năng trong cùng nguồn dữ liệu.

## Gọi LLM và SLA rule

**Gọi LLM:** khi confidence của model thấp hơn ngưỡng (mặc định 0.5, chỉnh được trên giao diện).

**SLA rule:**

| Urgent level | Priority | Thời hạn gốc |
| ------------ | -------- | ------------ |
| critical     | P1       | 1 giờ        |
| high         | P2       | 4 giờ        |
| medium       | P3       | 24 giờ       |
| low          | P4       | 72 giờ       |

Thời hạn được nhân với hệ số theo khách hàng (enterprise 0.5, growth 0.75, starter 1.0), tính từ lúc khách gửi. Các hệ số và tên team là giá trị tạm, sửa trong `ticket_system/config.py`.

## Cấu trúc thư mục

```
.
├── Dashboard/
│   └── Web_UI.py              # Giao diện Streamlit (file chạy chính)
├── ticket_system/             # Logic xử lý
│   ├── config.py              # Ngưỡng, SLA, team
│   ├── pipeline.py            # Luồng xử lý chính
│   ├── preprocessing.py       # Làm sạch văn bản
│   ├── filters.py             # Lọc spam, ticket trùng
│   ├── sla.py                 # Priority, deadline, team
│   ├── storage.py             # Lưu ticket vào SQLite
│   ├── report.py              # Bảng dữ liệu, xuất CSV
│   ├── llm_fallback.py        # Chỗ gọi API LLM (đang trống)
│   └── classifiers/
│       ├── base.py            # Khuôn chung cho model
│       ├── problem_type.py    # Model 1
│       └── urgency.py         # Model 2
├── models/                    # Model Problem Type và Urgency
├── data/                      # Dữ liệu train, validation, test
├── training/                  # Script train lại hai model
├── tests/                     # Kiểm thử
├── docs/                      # Ảnh kiến trúc, kế hoạch
├── notebooks/                 # Notebook thử nghiệm
└── requirements.txt
```

## Cài đặt và chạy

```bash
pip install -r requirements.txt
```

Nhánh này có sẵn hai model trong `models/problem_type/` và `models/urgency/`. Nếu cần train lại, chạy các lệnh sau.

```bash
python training/train_problem_type.py
python training/train_urgency.py
```

Chạy ứng dụng và kiểm thử:

```bash
streamlit run Dashboard/Web_UI.py
python -m pytest
```

Ví dụ file JSON đầu vào:

```json
{
  "content": "I was double charged on my latest invoice.",
  "customer_tier": "growth",
  "time_at": "2026-12-10T10:00:00+07:00"
}
```
