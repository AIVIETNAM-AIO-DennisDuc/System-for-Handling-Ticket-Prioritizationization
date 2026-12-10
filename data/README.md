# Polaris Support Tickets v2

- **Nguồn:** [Hugging Face — VladislavMarinovich/polaris-support-tickets-v2](https://huggingface.co/datasets/VladislavMarinovich/polaris-support-tickets-v2)
- **Ngôn ngữ:** Tiếng Anh
- **Quy mô:** ~24.000 support tickets

## Tổng quan

**Polaris Support Tickets v2** là bộ dữ liệu gồm gần 24.000 ticket hỗ trợ khách hàng tiếng Anh được mô phỏng cho một ứng dụng web. Nội dung các ticket bao quát nhiều tình huống vận hành thực tế như lỗi báo cáo (reporting issues), sự cố tích hợp (integration issues) và gián đoạn dịch vụ (service outages).

Bộ dữ liệu đặc biệt phù hợp để huấn luyện và đánh giá các bài toán phân loại văn bản đa nhãn hoặc đa đầu ra, vừa nhận diện **loại vấn đề**, vừa dự đoán **mức độ ưu tiên** của ticket.

## Cấu trúc dữ liệu & Nhãn

| Trường     | Vai trò          | Mô tả                                                            |
| :--------- | :--------------- | :--------------------------------------------------------------- |
| `subject`  | Input (Text)     | Tiêu đề ngắn gọn của ticket hỗ trợ                               |
| `body`     | Input (Text)     | Nội dung chi tiết mô tả vấn đề hoặc yêu cầu                      |
| `topic`    | Label / Metadata | Chủ đề của ticket                                                |
| `type`     | Label            | Loại vấn đề (ví dụ: lỗi báo cáo, tích hợp, gián đoạn dịch vụ...) |
| `priority` | Label            | Mức độ ưu tiên gồm 4 mức: `low`, `medium`, `high`, `critical`    |

## Ứng dụng phù hợp

- **Phân loại mức độ ưu tiên (`priority`):** Huấn luyện mô hình tự động xếp hạng ticket theo 4 mức (`low`, `medium`, `high`, `critical`) để hỗ trợ điều phối hàng đợi xử lý.
- **Phân loại loại/chủ đề vấn đề (`type`, `topic`):** Tự động gắn thẻ và định tuyến ticket tới đúng nhóm kỹ thuật/vận hành.
- **Triaging & Escalation pipeline:** Kết hợp `subject` và `body` làm đầu vào để thử nghiệm các mô hình NLP / LLM phân loại hoặc trích xuất thông tin trước khi đưa vào hệ thống thực tế.
