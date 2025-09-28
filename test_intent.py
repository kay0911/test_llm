from app.chatbot import classify_intent

if __name__ == "__main__":
    while True:
        user_input = input("💬 Nhập câu: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        intent = classify_intent(user_input)
        print(f"📌 Intent: {intent}\n")
