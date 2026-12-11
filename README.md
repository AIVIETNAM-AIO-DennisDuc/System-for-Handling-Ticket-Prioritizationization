# Hệ thống phân loại mức độ khẩn cấp của ticket hỗ trợ (ITSM)

## Giới thiệu

Dự án tự động hóa khâu **tiếp nhận và điều phối ticket hỗ trợ kỹ thuật** bằng NLP và Machine Learning. Với mỗi ticket, hệ thống:

1. Lọc spam và gộp ticket trùng.
2. Chạy song song hai model: phân loại **loại vấn đề** và **mức độ khẩn cấp**, kèm confidence score.
3. Gắn cờ xem lại khi confidence thấp. Bước gọi LLM đang chờ tích hợp.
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

### Baseline: Logistic Regression với TF-IDF theo từ

Baseline dùng TF-IDF theo từ đơn và cụm hai từ, với `C=1.0` và trọng số lớp cân bằng. Trên cùng 2.286 ticket test Polaris, baseline đạt Accuracy **99,61%**, Macro-F1 **0,9860** và nhận đúng **23/24** ca `critical`.

### Thuật toán so sánh

- **Logistic Regression (model chính)** dùng TF-IDF theo từ và cụm 3–5 ký tự trong từ, với `C=0.25` và trọng số lớp cân bằng.
- **Linear SVM** dùng TF-IDF theo từ và ký tự, hiệu chỉnh xác suất bằng sigmoid.
- **Random Forest** dùng TF-IDF theo từ, với độ sâu tối đa 64 và ít nhất hai mẫu mỗi lá.

### Kết quả trên tập test

Ba mô hình được chấm trên cùng 2.286 ticket test Polaris sau khi lọc trùng. Cột recall ghi số ca critical nhận đúng trên tổng số ca critical.

| Thuật toán | Accuracy | Macro-F1 | Recall `critical` |
| --- | ---: | ---: | ---: |
| **Logistic Regression (model chính)** | 99,13% | 0,9770 | 23/24 |
| Random Forest  | 98,99% | 0,9697 | 21/24 |
| Linear SVM | 98,73% | 0,9668 | 21/24 |

### Kết luận

**Sử dụng Logistic Regression cho hệ thống.**

- Trên test Polaris, Logistic Regression đạt Accuracy **99,13%** và Macro-F1 **0,9770**, cao hơn Random Forest đối chứng (**98,99%** và **0,9697**). Model nhận đúng **23/24** ca `critical`, so với **21/24** của Random Forest.

**Hạn chế.** Polaris là bộ dữ liệu mô phỏng, nên kết quả trên tập test có thể cao hơn hiệu quả trên ticket thực tế. Khi khách hàng mô tả sự cố theo cách khác với dữ liệu huấn luyện, mô hình vẫn có thể đánh giá thấp mức độ khẩn cấp. Cần kiểm chứng thêm trên ticket thực tế có nhãn.

## Gọi LLM và SLA rule

**Xử lý confidence thấp.** Hệ thống dùng ngưỡng mặc định 0,5, có thể chỉnh trên giao diện. Với phiên bản hiện tại, LLM fallback đang chờ tích hợp và ticket có confidence thấp được gắn cờ để nhân viên xem lại.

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
