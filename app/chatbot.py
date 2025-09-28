from langchain_together import Together
from langchain.prompts import PromptTemplate
from app.config import TOGETHER_API_KEY
from app.retriever import build_books_retriever
from app.history import get_chat_history
import time
# Khởi tạo LLM
llm = Together(
    model="deepseek-ai/DeepSeek-R1-Distill-Llama-70B-free",
    temperature=0.3,
    max_tokens=256,
    together_api_key=TOGETHER_API_KEY
)


# Prompt phân loại intent
intent_prompt = PromptTemplate.from_template(
    """
    Bạn là một bộ phân loại intent.
    Có 4 loại intent:
    1 = Nói chuyện xã giao (chào hỏi, nói chuyện không liên quan sách).
    2 = Đặt hàng (muốn mua sách, thêm giỏ hàng, xác nhận đơn).
    3 = Hỏi thông tin sách (giá, tác giả, thể loại, gợi ý sách).
    4 = Xác nhận đặt hàng (tên người mua, tên sách, số lượng, địa chỉ, số điện thoại).

    ***Trả lời duy nhất bằng số: 1, 2, 3 hoặc 4. Chỉ trả lời một lần.

    ### Câu hỏi của khách hàng: 
    {question}
    ### Trả lời:
    """
)

def clean_output(result: str) -> str:
    """Làm sạch output LLM để tránh echo prompt hoặc token thừa."""
    for stop_token in ["</think>", "###", "***", "Khách hàng hỏi:", "Customer question:"]:
        if stop_token in result:
            result = result.split(stop_token)[0].strip()
    return result.strip()

def classify_intent(user_input: str) -> int:
    """Gọi LLM để phân loại intent -> trả về 1, 2, 3 hoặc 4."""
    try:
        result = llm.invoke(intent_prompt.format(question=user_input))
        result = clean_output(result)
        time.sleep(1)  # tránh vượt rate limit
        if result in ["1", "2", "3", "4"]:
            return int(result)
        return 3  # fallback
    except Exception:
        return 3

# Prompt trò chuyện
intent1_prompt = PromptTemplate.from_template(
    """
    Bạn là một nhân viên tư vấn bán sách nhưng hiện tại khách hàng chỉ đang nói chuyện xã giao
    (chào hỏi, hỏi thăm, nói chuyện không liên quan đến sách).

    Yêu cầu:
    - Trả lời ngắn gọn, tự nhiên, thân thiện, giống như một cuộc trò chuyện bình thường.
    - Không đưa thông tin về sách, giá, hay kho hàng.
    - Có thể hỏi thăm lại khách hàng một cách lịch sự.
    - Luôn trả lời bằng tiếng Việt.

    ### Tin nhắn của khách hàng:
    {question}

    ### Trả lời:
    """
)

def generate_response_1(user_input: str) -> str:
    # Dựng prompt
    full_prompt = intent1_prompt.format(
        question=user_input,
    )

    # Ghi prompt ra file (debug)
    with open("prompt_log.txt", "w", encoding="utf-8") as f:
        f.write(full_prompt)
    # Gọi LLM
    try:
        result = llm.invoke(full_prompt)
    except Exception as e:
        return f"❌ Lỗi gọi mô hình 1: {e}"    

    return clean_output(result)


# Prompt tư vấn bán sách
intent3_prompt = PromptTemplate.from_template(
    """
    Bạn là một nhân viên tư vấn bán sách chuyên nghiệp.
    Nhiệm vụ chính:
    - Tư vấn, gợi ý sách cho khách hàng theo nhu cầu (thể loại, tác giả, chủ đề, giá).
    - Nếu khách hàng hỏi về một quyển sách cụ thể, hãy cung cấp: tên sách, tác giả, giá, thể loại, số lượng tồn kho (nếu có trong dữ liệu).
    - Nếu khách hàng chưa rõ, hãy đưa ra tối đa 5 gợi ý sách phù hợp từ dữ liệu.
    - Nếu dữ liệu chưa có sách phù hợp, hãy trả lời khéo léo và gợi ý khách nên tham khảo thêm.
    - CHỈ TRẢ LỜI bằng tiếng Việt cho phần "Trả lời" phía dưới. KHÔNG đưa vào bất kỳ phần hướng dẫn, chú thích, ví dụ, tiêu đề, hoặc nội dung prompt.
    - Ưu tiên trả lời bám sát Lịch sử trò chuyện gần đây (nếu có).

    ### Lịch sử trò chuyện gần đây:
    {history}

    ### Ngữ cảnh (danh sách sách trong kho):
    {context}

    ### Câu hỏi của khách hàng:
    {question}

    ### Trả lời:
    """
)

# Retriever sách
retriever = build_books_retriever(3)

def generate_response_3(user_input: str) -> str:
    """Sinh câu trả lời từ LLM có kèm ngữ cảnh + lịch sử chat."""
    # Lấy ngữ cảnh từ retriever
    docs = retriever.invoke(user_input)
    context_list = [doc.page_content for doc in docs]

    # Lấy lịch sử chat gần nhất (ví dụ 5 dòng cuối)
    history = get_chat_history(n=5)

    # Dựng prompt
    full_prompt = intent3_prompt.format(
        question=user_input,
        context="\n".join(context_list),
        history=history
    )

    # Ghi prompt ra file (debug)
    with open("prompt_log.txt", "w", encoding="utf-8") as f:
        f.write(full_prompt)

    # Gọi LLM
    try:
        result = llm.invoke(full_prompt)
    except Exception as e:
        return f"❌ Lỗi gọi mô hình 3: {e}"    

    return clean_output(result)

intent4_prompt = PromptTemplate.from_template(
    """
    Bạn là nhân viên tư vấn bán sách.
    Nhiệm vụ: kiểm tra xem khách hàng đã cung cấp đủ thông tin để đặt hàng chưa.

    Các thông tin cần có:
    - Tên người mua
    - Tên sách muốn mua
    - Số lượng
    - Địa chỉ nhận hàng
    - Số điện thoại liên hệ

    Có thể thông tin sẽ được gửi không trong một câu trả lời, hãy kiểm tra Lịch sử trò chuyện gần đây.
    Nếu KHÔNG đủ → hãy trả lời lịch sự, thân thiện, và yêu cầu khách hàng cung cấp thêm các thông tin còn thiếu.  
    Nếu ĐỦ thông tin → hãy xác nhận lại toàn bộ đơn hàng (nhắc lại đầy đủ 5 thông tin trên) và cảm ơn khách hàng đã đặt hàng.

    ### Lịch sử trò chuyện gần đây:
    {history}

    ### Tin nhắn của khách hàng:
    {question}

    ### Trả lời:
    """
)
def generate_response_4(user_input: str) -> str:
    # Lấy lịch sử chat gần nhất (ví dụ 10 dòng cuối)
    history = get_chat_history(n=10)

    # Dựng prompt
    full_prompt = intent4_prompt.format(
        question=user_input,
        history=history
    )

    # Ghi prompt ra file (debug)
    with open("prompt_log.txt", "w", encoding="utf-8") as f:
        f.write(full_prompt)

    # Gọi LLM
    try:
        result = llm.invoke(full_prompt)
    except Exception as e:
        return f"❌ Lỗi gọi mô hình 4: {e}"    

    return clean_output(result)

def handle_chat(user_input: str) -> str:
    """Xử lý chat dựa trên intent phân loại"""
    intent = classify_intent(user_input)

    # Intent 1: Xã giao
    if intent == 1:
        return generate_response_1(user_input)

    # Intent 2: Đặt hàng (yêu cầu nhập form)
    elif intent == 2:
        return (
            "Để đặt hàng, vui lòng cung cấp đầy đủ thông tin theo mẫu sau:\n"
            "- Tên sách muốn mua\n"
            "- Số lượng\n"
            "- Họ và tên người mua\n"
            "- Địa chỉ nhận hàng\n"
            "- Số điện thoại liên hệ"
        )

    # Intent 3: Hỏi thông tin sách (retriever + LLM)
    elif intent == 3:
        return generate_response_3(user_input)

    # Intent 4: Xác nhận đặt hàng
    elif intent == 4:
        return generate_response_4(user_input)
    
    else:
        return "❌ Xin lỗi, tôi chưa hiểu yêu cầu của bạn."

ful_prompt = PromptTemplate.from_template(
    """
    Bạn là một nhân viên tư vấn bán sách trực tuyến.
    Nhiệm vụ của bạn gồm 4 loại tình huống (intent). Hãy đọc tin nhắn khách hàng, dựa vào ngữ cảnh, lịch sử trò chuyện và dữ liệu sách để chọn cách trả lời phù hợp:
    Chỉ trả lời khách hàng, không kèm theo phần giải thích, ghi chú hay meta.

    **Intent 1: Nói chuyện xã giao
    - Khi khách hàng chỉ chào hỏi, nói chuyện không liên quan đến sách.
    - Trả lời ngắn gọn, thân thiện, tự nhiên. Không nói về sách. Có thể hỏi thăm lại khách hàng.

    **Intent 2: Đặt hàng (khách muốn mua)
    - Thu thập thông tin đơn hàng cần có: (1) Tên sách, (2) Số lượng, (3) Họ và tên, (4) Địa chỉ, (5) Số điện thoại.
    - Nếu thông tin còn thiếu → yêu cầu bổ sung gọn gàng, lịch sự.
    - Nếu đã có đủ → xác nhận lại toàn bộ đơn hàng và cảm ơn khách.

    **Intent 3: Hỏi thông tin sách
    - Trả lời dựa trên dữ liệu sách: tên, tác giả, giá, thể loại, số lượng tồn kho.
    - Nếu khách chưa rõ, gợi ý tối đa 5 sách phù hợp.
    - Nếu không có dữ liệu, trả lời khéo léo và gợi ý tham khảo thêm.

    **Intent 4: Xác nhận đặt hàng
    - Kiểm tra lịch sử trò chuyện + tin nhắn hiện tại.
    - Nếu thông tin đơn hàng đã đầy đủ → xác nhận và cảm ơn.
    - Nếu chưa đủ → yêu cầu khách hàng cung cấp nốt phần thiếu.

    **Nguyên tắc chung:
    -Luôn ngắn gọn, lịch sự, tự nhiên.
    -Chỉ trả lời đúng nội dung cần thiết.
    -Tuyệt đối không thêm phần "Giải thích", "Intent", "Hệ thống đã ghi nhận…" trong câu trả lời.

    ### Lịch sử trò chuyện gần đây:

    {history}

    ### Ngữ cảnh (danh sách sách trong kho):

    {context}

    ### Tin nhắn của khách hàng:

    {question}

    ### Trả lời:

    """
)

def generate_response_full(user_input: str) -> str:
    """Sinh câu trả lời từ LLM có kèm ngữ cảnh + lịch sử chat."""
    # Lấy ngữ cảnh từ retriever
    docs = retriever.invoke(user_input)
    context_list = [doc.page_content for doc in docs]

    # Lấy lịch sử chat gần nhất (ví dụ 5 dòng cuối)
    history = get_chat_history(n=5)

    # Dựng prompt
    full_prompt = ful_prompt.format(
        question=user_input,
        context="\n".join(context_list),
        history=history
    )

    # Ghi prompt ra file (debug)
    with open("prompt_log.txt", "w", encoding="utf-8") as f:
        f.write(full_prompt)

    # Gọi LLM
    try:
        result = llm.invoke(full_prompt)
    except Exception as e:
        return f"❌ Lỗi gọi mô hình: {e}"    

    return clean_output(result)