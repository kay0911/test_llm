import os
import glob
import json

def load_latest_chat_history(folder: str = "history") -> list[dict]:
    """
    Lấy lịch sử chat gần nhất (file JSON mới nhất trong thư mục history).
    Trả về list các dict [{"role": "user/assistant", "content": "..."}]
    """
    # Tìm tất cả file JSON trong thư mục
    files = glob.glob(os.path.join(folder, "chat_history_*.json"))
    if not files:
        return []

    # Sắp xếp theo thời gian chỉnh sửa (mới nhất trước)
    latest_file = max(files, key=os.path.getmtime)

    with open(latest_file, "r", encoding="utf-8") as f:
        history = json.load(f)

    return history

def get_chat_history(n: int = 5, folder: str = "history") -> str:
    """
    Lấy n lượt chat gần nhất từ file JSON mới nhất trong thư mục history.
    Trả về chuỗi text để đưa vào prompt.
    """
    history_data = load_latest_chat_history(folder)
    if not history_data:
        return ""

    # Chỉ lấy n phần tử cuối (n lượt chat gần nhất)
    latest = history_data[-n:]

    # Ghép thành text
    history = ""
    for item in latest:
        role = "Khách hàng" if item["role"] == "user" else "Bot"
        history += f"{role}: {item['content']}\n"

    return history.strip()
