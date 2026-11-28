import os
import re
import csv
import unicodedata
from datetime import datetime
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Vinamilk AI Customer Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXCEL_FILE = "VINAMILK.xlsx"
LOG_FILE = "chat_history.csv"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]


def normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_product_catalog(excel_path: str) -> List[dict]:
    """Đọc đầy đủ thông tin và link sản phẩm từ file Excel làm nguồn tham chiếu chính."""
    if not os.path.exists(excel_path):
        return []
    try:
        df = pd.read_excel(excel_path).fillna("")
    except Exception:
        return []

    records = []
    for _, row in df.iterrows():
        name = ""
        url = ""
        fields = []

        for col in df.columns:
            col_str = str(col).strip()
            col_norm = normalize_text(col_str)
            val = re.sub(r"\s+", " ", str(row[col]).strip())
            if not val:
                continue

            if not url and ("http://" in val or "https://" in val):
                m = re.search(r"https?://[^\s)\]]+", val)
                if m:
                    url = m.group(0)
                continue

            if not name and any(k in col_norm for k in ["ten", "san pham", "product", "name"]):
                name = val
            else:
                fields.append(f"{col_str}: {val}")

        if not name:
            for col in df.columns:
                val = re.sub(r"\s+", " ", str(row[col]).strip())
                if val and not val.startswith("http"):
                    name = val
                    break

        if name:
            blob = f"{name} " + " ".join(fields)
            records.append({
                "name": name,
                "norm": normalize_text(blob),
                "url": url or "https://www.vinamilk.com.vn/",
                "details": " | ".join(fields),
            })
    return records


PRODUCT_CATALOG = load_product_catalog(EXCEL_FILE)


def retrieve_relevant_context(query: str, limit: int = 6) -> str:
    q_norm = normalize_text(query)
    if not q_norm or not PRODUCT_CATALOG:
        return ""

    stopwords = {
        "sua", "vinamilk", "gia", "bao", "nhieu", "loai", "cho", "cua", "tu",
        "van", "toi", "bi", "di", "ung", "nen", "tranh", "san", "pham", "nao",
        "la", "gi", "thi", "va", "hay", "co", "khong", "duoc", "nhung", "tot",
        "ve", "thong", "tin", "chi", "tiet"
    }
    tokens = [t for t in q_norm.split() if len(t) >= 2 and t not in stopwords]
    if not tokens:
        tokens = [t for t in q_norm.split() if len(t) >= 2]

    if any(k in q_norm for k in ["di ung", "lactose", "dam sua", "dau nanh", "hat", "gluten"]):
        tokens.extend(["sua", "dau nanh", "hat", "bot", "chua", "tuoi", "thanh phan"])

    scored = []
    for item in PRODUCT_CATALOG:
        score = sum(1 for tk in tokens if tk in item["norm"])
        if q_norm in item["norm"]:
            score += 4
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_items = [item for _, item in scored[:limit]]
    if not top_items:
        return ""

    lines = []
    for it in top_items:
        detail_part = f" ({it['details']})" if it["details"] else ""
        lines.append(f"- Tên: {it['name']}{detail_part} | Link: {it['url']}")

    return (
        "\n\n[Dữ liệu từ file VINAMILK.xlsx của người dùng — ưu tiên làm căn cứ chính kết hợp website https://www.vinamilk.com.vn/, KHÔNG dùng nguồn ngoài không kiểm chứng]:\n"
        + "\n".join(lines)
    )


def log_chat(user_msg: str, bot_reply: str, model_used: str):
    file_exists = os.path.exists(LOG_FILE)
    try:
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "model", "user_message", "bot_reply"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), model_used, user_msg, bot_reply])
    except Exception:
        pass


SYSTEM_INSTRUCTION = """
Bạn là Trợ lý AI Tư vấn Khách hàng của Vinamilk.

NGUỒN DỮ LIỆU BẮT BUỘC:
- Chỉ sử dụng dữ liệu từ file của người dùng (VINAMILK.xlsx) được cung cấp kèm câu hỏi và thông tin từ website chính thức của Vinamilk (https://www.vinamilk.com.vn/).
- TUYỆT ĐỐI KHÔNG lấy thông tin từ các nguồn bên ngoài khác chưa được kiểm chứng. Nếu mục nào không có trong file và không xác thực được từ website Vinamilk, hãy ghi rõ là chưa có thông tin xác thực trên hệ thống/website thay vì tự bịa hoặc lấy nguồn ngoài.

QUY TẮC TRẢ LỜI THEO TÌNH HUỐNG:
1. KHI HỎI VỀ GIÁ CỦA SẢN PHẨM:
   - Lấy thông tin giá / quy cách trong file dữ liệu của người dùng làm CHÍNH, kết hợp đối chiếu với thông tin trên https://www.vinamilk.com.vn/.
   - Tập trung trọng tâm vào tên sản phẩm và mức giá/quy cách tham khảo (ngăn cách nhiều mức giá/quy cách bằng dấu "/" để giao diện tự tách dòng), kèm link sản phẩm trên một dòng riêng. Không lan man sang các mục khác trừ khi được hỏi thêm.
2. KHI HỎI VỀ 1 SẢN PHẨM CỤ THỂ (ví dụ: "sữa socola", tên dòng sữa/sản phẩm cụ thể):
   - Trả lời ĐẦY ĐỦ các thông tin của sản phẩm đó bằng cách tổng hợp từ file dữ liệu của người dùng + website https://www.vinamilk.com.vn/, trình bày rõ từng mục trên các dòng riêng:
     Tên sản phẩm (1 dòng riêng)
     Đối tượng sử dụng: ...
     Thành phần chính: ...
     Công dụng: ...
     Hướng dẫn sử dụng: ...
     Giá bán tham khảo: ...
     Link sản phẩm (1 dòng riêng ở cuối thẻ sản phẩm)
3. KHI HỎI GỢI Ý / LIỆT KÊ NHÓM SẢN PHẨM (ví dụ: "sản phẩm tốt cho trẻ em"):
   - Nêu tên sản phẩm, đối tượng/độ tuổi, điểm nổi bật/công dụng ngắn gọn và link sản phẩm cho từng sản phẩm dựa trên file + website Vinamilk.
4. KHI HỎI VỀ DỊ ỨNG / NÊN TRÁNH SẢN PHẨM NÀO:
   - Phân tích nhóm thành phần liên quan dựa trên file và website Vinamilk, gợi ý nhóm thay thế phù hợp và khuyên kiểm tra bao bì / tư vấn bác sĩ khi dị ứng nặng.
5. Trả lời bằng tiếng Việt rõ ràng, mạch lạc, không sao chép nguyên văn cả dòng thô dài dòng từ file.
""".strip()


class HistoryItem(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[HistoryItem]] = []


@app.get("/")
async def serve_home():
    return FileResponse("index.html")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "has_api_key": bool(GEMINI_API_KEY),
        "catalog_count": len(PRODUCT_CATALOG),
    }


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest):
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")

    if not GEMINI_API_KEY:
        return {
            "reply": "Hệ thống chưa nhận được GEMINI_API_KEY trên Render. Bạn vào mục Environment trên Render để thêm biến GEMINI_API_KEY nhé.",
            "model": "no-key",
        }

    context_hint = retrieve_relevant_context(user_message, limit=6)
    client = genai.Client(api_key=GEMINI_API_KEY)

    contents = []
    for item in (payload.history or [])[-6:]:
        role = "user" if item.role == "user" else "model"
        if item.text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=item.text)]))

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message + context_hint)],
        )
    )

    last_error = ""
    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.3,
                    max_output_tokens=1200,
                ),
            )
            reply_text = (response.text or "").strip()
            if reply_text:
                log_chat(user_message, reply_text, model_name)
                return {"reply": reply_text, "model": model_name}
        except Exception as exc:
            last_error = str(exc)
            continue

    log_chat(user_message, f"[ERROR] {last_error}", "error")
    return {
        "reply": "Chào bạn, hiện trợ lý AI đang tạm thời quá tải hoặc bận xử lý. Bạn có thể tham khảo trực tiếp thông tin sản phẩm tại https://www.vinamilk.com.vn/",
        "model": "fallback",
    }