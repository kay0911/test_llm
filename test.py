import json
import os
from datetime import datetime
from app.chatbot import handle_chat, generate_response_full

print("=== Chatbot Test Mode ===")
print("Nhập câu hỏi (gõ 'exit' để thoát)\n")

# Chuẩn bị thư mục history
os.makedirs("history", exist_ok=True)

# Tạo file JSON cho phiên chat này
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"chat_history_{timestamp}.json"
filepath = os.path.join("history", filename)

# Tạo list lưu toàn bộ hội thoại
chat_history = []

def save_history():
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, ensure_ascii=False, indent=2)

while True:
    user_input = input("👤 Bạn: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Kết thúc phiên trò chuyện.")
        print(f"📁 Lịch sử trò chuyện đã được lưu vào: {filepath}")
        break

    # User -> append
    chat_history.append({"role": "user", "content": user_input})
    save_history()  # Lưu ngay

    print("🤖 Chatbot đang trả lời...\n")
    response = generate_response_full(user_input)

    # Assistant -> append
    chat_history.append({"role": "assistant", "content": response})
    save_history()  # Lưu ngay

    print("🤖 Chatbot:", response)
    print("\n" + "-"*60 + "\n")
