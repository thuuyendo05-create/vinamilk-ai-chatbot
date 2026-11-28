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
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash-lite",
]


def normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_product_catalog(excel_path: str) -> List[dict]:
    """Đọc dữ liệu sản phẩm và link từ Excel làm nguồn tham chiếu."""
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
        summary_parts = []

        for col in df.columns:
            col_norm = normalize_text(col)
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
                summary_parts.append(f"{col}: {val}")

        if not name:
            for col in df.columns:
                val = re.sub(r"\s+", " ", str(row[col]).strip())
                if val and not val.startswith("http"):
                    name = val
                    break

        if name:
            blob = f"{name} " + " ".join(summary_parts)
            records.append({
                "name": name,
                "norm": normalize_text(blob),
                "url": url or "https://www.vinamilk.com.vn/",
                "summary": " | ".join(summary_parts[:5]),
            })
    return records


PRODUCT_CATALOG = load_product_catalog(EXCEL_FILE)


def retrieve_relevant_context(query: str, limit: int = 5) -> str:
    q_norm = normalize_text(query)
    if not q_norm or not PRODUCT_CATALOG:
        return ""

    stopwords = {
        "sua", "vinamilk", "gia", "bao", "nhieu", "loai", "cho", "cua", "tu",
        "van", "toi", "bi", "di", "ung", "nen", "tranh", "san", "pham", "nao",
        "la", "gi", "thi", "va", "hay", "co", "khong", "duoc", "nhung"
    }
    tokens = [t for t in q_norm.split() if len(t) >= 2 and t not in stopwords]
    if not tokens:
        tokens = [t for t in q_norm.split() if len(t) >= 2]

    # Mở rộng từ khóa cho các câu hỏi dị ứng / thành phần
    if any(k in q_norm for k in ["di ung", "lactose", "dam sua", "dau nanh", "hat", "gluten"]):
        tokens.extend(["sua", "dau nanh", "hat", "bot", "chua", "tuoi", "thanh phan"])

    scored = []
    for item in PRODUCT_CATALOG:
        score = sum(1 for tk in tokens if tk in item["norm"])
        if q_norm in item["norm"]:
            score += 3
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_items = [item for _, item in scored[:limit]]
    if not top_items:
        return ""

    lines = []
    for it in top_items:
        lines.append(f"- {it['name']} | {it['summary']} | Link: {it['url']}")
    return "\n\n[Dữ liệu tham chiếu từ file nội bộ — chỉ chắt lọc đúng ý người dùng hỏi, KHÔNG sao chép nguyên cục]:\n" + "\n".join(lines)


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
Bạn là Trợ lý AI Tư vấn Khách hàng của Vinamilk, kết hợp kiến thức về danh mục sản phẩm trên website https://www.vinamilk.com.vn/ và dữ liệu tham chiếu được cung cấp.

QUY TẮC CỐT LÕI — TRẢ LỜI ĐÚNG TRỌNG TÂM, KHÔNG DÀI DÒNG LAN MAN:
1. Chỉ trả lời ĐÚNG thông tin trọng tâm mà người dùng đang hỏi; KHÔNG tự thêm các mục không được hỏi (ví dụ: hỏi giá thì chỉ nói giá/quy cách, không liệt kê thành phần, đối tượng hay HDSD; hỏi cách dùng/HDSD thì chỉ nói HDSD; hỏi đối tượng/dị ứng thì tập trung vào đối tượng hoặc nhóm sản phẩm cần tránh/lưu ý).
2. TUYỆT ĐỐI KHÔNG bê nguyên văn cả dòng dữ liệu thô từ file/bảng vào câu trả lời. Hãy tổng hợp, diễn đạt lại tự nhiên, gọn gàng, dễ đọc.
3. Khi người dùng hỏi về DỊ ỨNG hoặc NÊN TRÁNH SẢN PHẨM NÀO:
   - Phân tích rõ các nhóm sản phẩm Vinamilk thường chứa thành phần liên quan (như đạm sữa bò/lactose trong sữa tươi, sữa chua, sữa bột; đậu nành/hạt trong sữa hạt; lúa mạch/ngũ cốc...).
   - Gợi ý nhóm sản phẩm thay thế phù hợp hơn (ví dụ sữa hạt nếu không dung nạp lactose/đạm sữa bò, hoặc ngược lại tùy loại dị ứng) và nhắc người dùng kiểm tra kỹ bảng thành phần trên bao bì / tham khảo ý kiến bác sĩ nếu dị ứng nặng.
4. Nếu có đề cập sản phẩm cụ thể, gắn link sản phẩm tương ứng (từ dữ liệu tham chiếu nếu có, hoặc https://www.vinamilk.com.vn/) ở cuối mỗi sản phẩm trên một dòng riêng để giao diện hiển thị nút mở sản phẩm.
5. Trả lời bằng tiếng Việt ngắn gọn, rõ ý, giữ đúng phong cách tư vấn của Vinamilk.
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
    return {"status": "ok", "catalog_count": len(PRODUCT_CATALOG)}


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest):
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")

    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Chưa cấu hình biến môi trường GEMINI_API_KEY trên server.")

    context_hint = retrieve_relevant_context(user_message, limit=5)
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

    last_error = None
    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.35,
                    max_output_tokens=900,
                ),
            )
            reply_text = (response.text or "").strip()
            if reply_text:
                log_chat(user_message, reply_text, model_name)
                return {"reply": reply_text, "model": model_name}
        except Exception as exc:
            last_error = str(exc)
            continue

    fallback_reply = (
        "Chào bạn, hiện trợ lý AI của Vinamilk đang tạm thời bận. "
        "Bạn có thể xem thông tin sản phẩm chi tiết tại https://www.vinamilk.com.vn/"
    )
    log_chat(user_message, f"[FALLBACK] {last_error}", "fallback")
    return {"reply": fallback_reply, "model": "fallback"}