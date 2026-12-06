from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

system_prompt = """
    Assume you are the system that classify ticket supporting the customers

    Classify tickets using criterias as below:
    - category only chooses in the list: [bug_payment, login_issue, server_down, account, feature_request, other]
    - urgency only chooses in the list: [critical, high, medium, low]
      + critical: system is down or there is financial loss, affecting many users
      + high: core feature is broken, no workaround available
      + medium: issue has a temporary workaround
      + low: question or feedback/suggestion

    Result should only return as JSON format, no explain and no yapping:
    {"category": "...", "urgency": "..."}

    """

def llm_classify(text: str) -> dict:
    # 1. Ghép prompt: hướng dẫn cố định (system) + text (user)
    # 2. Gọi API OpenAI, timeout 10 s, bật JSON mode
    # 3. Kiểm tra nhãn có nằm trong danh sách cho phép không
    # 4. Có lỗi ở bất kỳ bước nào thì trả về nhãn mặc định

    response = client.responses.create(
    model="gpt-6-luna",
      input=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ticket_content}
      ]
    )

    print(response.output_text)


if __name__ == "__main__":
   ticket_content = "hey, the server is down, we need the IT team to fix this"
   output_text_result = llm_classify(ticket_content)
   print(f"The output of LLM: {output_text_result}")
   

