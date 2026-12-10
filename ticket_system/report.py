"""Chuyển dữ liệu ticket thành bảng cho dashboard và báo cáo."""
import pandas as pd

from . import sla


def build_ticket_table(tickets):
    table = pd.DataFrame(tickets)
    if table.empty:
        return table
    now = sla.now_utc()

    def status_of(row):
        if row["status"] != "open" or pd.isna(row["deadline"]):
            return "-"
        return sla.sla_status(row["priority"], row["customer_tier"],
                              sla.parse_time(row["deadline"]), now)

    table["sla_status"] = table.apply(status_of, axis=1)
    table["waiting_hours"] = [round((now - sla.parse_time(value)).total_seconds() / 3600, 1)
                              for value in table["created_at"]]
    return table


def to_csv(table):
    """Xuất CSV. Thêm dấu ' trước ô bắt đầu bằng ký tự công thức để Excel không chạy nó."""
    def escape(value):
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) and value != "-":
            return "'" + value
        return value

    return table.apply(lambda column: column.map(escape)).to_csv(index=False).encode("utf-8-sig")
