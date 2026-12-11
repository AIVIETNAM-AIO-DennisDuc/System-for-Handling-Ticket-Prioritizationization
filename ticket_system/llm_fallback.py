"""CHỖ TRỐNG: gọi API LLM bên ngoài khi model không đủ tự tin. Nhóm tự viết."""


def llm_classify(content: str) -> dict | None:
    """Phân loại lại ticket bằng LLM.

    Đầu vào : nội dung gốc của ticket.
    Đầu ra  : {"problem_type": "...", "urgency": "..."}, nhãn lấy trong config.py.
              Trả về None nếu không phân loại được.

    Khi viết nên: đặt timeout, đọc API key từ biến môi trường,
    che thông tin cá nhân trước khi gửi nội dung ra ngoài.
    """
    # TODO: gọi API bên ngoài tại đây
    return None
