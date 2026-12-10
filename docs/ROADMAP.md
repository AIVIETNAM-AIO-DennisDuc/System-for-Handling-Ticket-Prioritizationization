# Phương án hoàn thiện dự án

## Kiến trúc
`Ticket JSON -> lọc spam/trùng -> [problem type || urgency] -> LLM nếu confidence thấp -> SLA rule -> hàng đợi -> phản hồi -> train lại`

Giữ một ứng dụng Streamlit + SQLite. Chỉ tách API (FastAPI) khi cần nhận ticket tự động từ hệ thống khác.

## Việc cần làm, theo thứ tự

| # | Việc | Ai | Hoàn thành khi |
|---|---|---|---|
| 1 | Ghép model urgency thật | Người làm urgency | Sidebar hết cảnh báo chưa tích hợp |
| 2 | Thống nhất SLA, hệ số theo tier, tên team (`config.py`) | Cả nhóm | Có bảng được cả nhóm duyệt |
| 3 | Đánh giá cả luồng trên test: độ đúng của priority, tỷ lệ gọi LLM, độ trễ | Cả nhóm | Có bảng số liệu trong báo cáo |
| 4 | Viết phần gọi API LLM và thử thật, đo độ đúng trên các ticket confidence thấp | 1 người | Biết LLM có hơn model không |
| 5 | Thử embedding + CatBoost (phần Deep Learning) | Người làm model | Có so sánh với bản hiện tại |
| 6 | Quy trình train lại từ phản hồi, chỉ thay model khi điểm không giảm | Người làm model | Chạy được từ file báo cáo |
| 7 | Sửa README gốc và data/README cho đúng đề tài và đúng cột dữ liệu | 1 người | Mô tả khớp code |

Việc 1-3 là bắt buộc để demo. Việc 5 bắt buộc nếu đề tài yêu cầu Deep Learning.

## Chưa nằm trong phạm vi
Đăng nhập và phân quyền, nhận ticket từ email/chat, thông báo khi sắp quá hạn.

## Giới hạn hiện tại
- Luật spam và trùng còn đơn giản.
- Dữ liệu tiếng Anh, mô phỏng.
- Ticket đã đóng chưa được tính vào tỷ lệ đúng hạn.
