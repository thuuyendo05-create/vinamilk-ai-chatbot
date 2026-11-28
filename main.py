import csv
import os
import re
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

app = FastAPI(title="Vinamilk Smart Product Assistant")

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
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
]


def normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_excel_products(excel_path: str) -> List[dict]:
    if not os.path.exists(excel_path):
        return []
    try:
        df = pd.read_excel(excel_path).fillna("")
    except Exception:
        return []

    products = []
    for idx, row in df.iterrows():
        item = {
            "id": int(idx) + 1,
            "name": "",
            "group": "",
            "target": "",
            "price": "",
            "ingredient": "",
            "nutrition": "",
            "usage": "",
            "url": "",
            "raw_summary": "",
            "norm": "",
        }
        all_texts = []

        for col in df.columns:
            val = str(row[col]).strip()
            if not val or val.lower() in {"nan", "none", "null", "-"}:
                continue

            col_norm = normalize_text(col)
            all_texts.append(f"{col}: {val}")

            if not item["url"] and ("http://" in val or "https://" in val):
                m = re.search(r"https?://[^\s)\]]+", val)
                if m:
                    item["url"] = m.group(0).strip()
                continue

            if not item["name"] and any(k in col_norm for k in ["ten", "san pham", "product", "name", "tieu de"]):
                item["name"] = val
            elif not item["group"] and any(k in col_norm for k in ["nhom", "danh muc", "loai", "dong", "category", "nganh"]):
                item["group"] = val
            elif not item["target"] and any(k in col_norm for k in ["doi tuong", "do tuoi", "phu hop", "target", "age"]):
                item["target"] = val
            elif not item["price"] and any(k in col_norm for k in ["gia", "price", "vnd", "don gia"]):
                item["price"] = val
            elif not item["ingredient"] and any(k in col_norm for k in ["thanh phan", "dac diem", "mo ta", "cong dung", "ingredient", "detail"]):
                item["ingredient"] = val
            elif not item["nutrition"] and any(k in col_norm for k in ["dinh duong", "nutrition", "nang luong"]):
                item["nutrition"] = val
            elif not item["usage"] and any(k in col_norm for k in ["huong dan", "cach dung", "cach pha", "su dung", "usage"]):
                item["usage"] = val

        if not item["name"]:
            for col in df.columns:
                val = str(row[col]).strip()
                if val and not val.startswith("http") and len(val) > 2:
                    item["name"] = val
                    break

        combined = " ".join([
            item["name"], item["group"], item["target"], item["price"],
            item["ingredient"], item["nutrition"], item["usage"], " ".join(all_texts)
        ])
        item["norm"] = normalize_text(combined)
        item["raw_summary"] = " | ".join(all_texts[:6])

        if item["name"] or item["norm"]:
            products.append(item)

    return products


EXCEL_PRODUCTS = load_excel_products(EXCEL_FILE)


def detect_intent(q_norm: str) -> str:
    if any(k in q_norm for k in ["di ung", "khong dung duoc", "khong nen dung", "tranh", "lactose", "dau nanh", "hat", "oc cho", "hanh nhan", "dam sua"]):
        return "allergy"
    if any(k in q_norm for k in ["gia", "bao nhieu", "tien", "don gia", "quy cach", "loc", "thung", "hop"]):
        return "price"
    if any(k in q_norm for k in ["cach dung", "huong dan", "cach pha", "su dung", "bao quan", "uong"]):
        return "usage"
    if any(k in q_norm for k in ["thanh phan", "dinh duong", "cong dung", "cho tre", "do tuoi", "doi tuong"]):
        return "detail"
    return "general"


def search_relevant_products(query: str, intent: str, limit: int = 6) -> List[dict]:
    q_norm = normalize_text(query)
    if not EXCEL_PRODUCTS:
        return []

    # Nếu hỏi về dị ứng, ưu tiên quét cả các từ khóa thành phần liên quan
    if intent == "allergy":
        allergy_terms = []
        if "lactose" in q_norm:
            allergy_terms.extend(["lactose", "sua tuoi", "sua dac", "pho mai", "vang sua", "sua chua"])
        if "dau nanh" in q_norm or "soy" in q_norm:
            allergy_terms.extend(["dau nanh", "sua dau nanh", "hat"])
        if any(w in q_norm for w in ["hat", "oc cho", "hanh nhan", "macca", "dau phong"]):
            allergy_terms.extend(["hat", "oc cho", "hanh nhan", "macca", "dau phong", "sua hat"])

        base_tokens = [
            t for t in q_norm.split()
            if len(t) >= 2 and t not in {"bi", "di", "ung", "thi", "khong", "nen", "dung", "san", "pham", "nao", "toi", "minh", "ban"}
        ]
        tokens = list(dict.fromkeys(base_tokens + allergy_terms))
        if not tokens:
            tokens = ["sua", "hat", "dau nanh", "lactose"]
    else:
        stop_words = {
            "sua", "vinamilk", "gia", "bao", "nhieu", "loai", "cho", "cua", "tu",
            "van", "hoi", "ve", "cac", "dong", "san", "pham", "muon", "biet",
            "xem", "nao", "gi", "co", "va", "hay", "la", "thi", "toi", "minh", "ban", "tien"
        }
        tokens = [t for t in q_norm.split() if len(t) >= 2 and t not in stop_words]
        if not tokens:
            tokens = [t for t in q_norm.split() if len(t) >= 2]

    scored = []
    for prod in EXCEL_PRODUCTS:
        name_norm = normalize_text(prod["name"])
        score = 0
        for tk in tokens:
            if tk in name_norm:
                score += 4
            elif tk in prod["norm"]:
                score += 2
        if q_norm and q_norm in prod["norm"]:
            score += 5
        if score > 0:
            scored.append((score, prod))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:limit]]


def build_focused_fallback(query: str, intent: str, matched: List[dict]) -> str:
    """Trả lời đúng trọng tâm câu hỏi từ dữ liệu Excel khi AI không khả dụng."""
    if not EXCEL_PRODUCTS:
        return (
            f"Chào bạn, hiện chưa có dữ liệu trong {EXCEL_FILE}. "
            "Bạn có thể tham khảo thông tin sản phẩm tại:\nhttps://www.vinamilk.com.vn/"
        )

    if intent == "allergy":
        lines = [
            "Chào bạn, nếu bạn có cơ địa dị ứng hoặc nhạy cảm thành phần, nên cân nhắc kỹ trước khi dùng các sản phẩm chứa thành phần liên quan dưới đây (đồng thời kiểm tra nhãn thực tế hoặc hỏi ý kiến bác sĩ):",
        ]
        targets = matched if matched else EXCEL_PRODUCTS[:4]
        for p in targets:
            lines.append(p["name"] or f"Sản phẩm #{p['id']}")
            if p["ingredient"]:
                lines.append(f"Đặc điểm / Thành phần: {p['ingredient']}")
            elif p["group"]:
                lines.append(f"Nhóm: {p['group']}")
            lines.append(f"Lưu ý: Kiểm tra thành phần gây dị ứng trên bao bì trước khi sử dụng.")
            lines.append(p["url"] or "https://www.vinamilk.com.vn/")
        return "\n".join(lines)

    if intent == "price":
        if not matched:
            return f"Chào bạn, mình chưa thấy mục giá khớp với \"{query}\" trong file dữ liệu.\nhttps://www.vinamilk.com.vn/"
        lines = [f"Chào bạn, đây là thông tin giá tham khảo cho \"{query}\":"]
        for p in matched:
            lines.append(p["name"] or f"Sản phẩm #{p['id']}")
            lines.append(f"Giá bán tham khảo: {p['price'] or 'Liên hệ hoặc xem chi tiết trên website'}")
            lines.append(p["url"] or "https://www.vinamilk.com.vn/")
        return "\n".join(lines)

    if not matched:
        return f"Chào bạn, mình chưa tìm thấy mục phù hợp với \"{query}\" trong dữ liệu.\nhttps://www.vinamilk.com.vn/"

    lines = [f"Chào bạn, dưới đây là phần thông tin liên quan đến \"{query}\":"]
    for p in matched[:4]:
        lines.append(p["name"] or f"Sản phẩm #{p['id']}")
        if intent == "usage" and p["usage"]:
            lines.append(f"Hướng dẫn sử dụng: {p['usage']}")
        elif intent == "detail":
            if p["target"]:
                lines.append(f"Đối tượng sử dụng: {p['target']}")
            if p["ingredient"]:
                lines.append(f"Đặc điểm / Thành phần: {p['ingredient']}")
            if p["nutrition"]:
                lines.append(f"Thông tin dinh dưỡng: {p['nutrition']}")
        else:
            if p["group"]:
                lines.append(f"Nhóm: {p['group']}")
            if p["price"]:
                lines.append(f"Giá bán tham khảo: {p['price']}")
            if p["ingredient"]:
                lines.append(f"Đặc điểm / Thành phần: {p['ingredient']}")
        lines.append(p["url"] or "https://www.vinamilk.com.vn/")
    return "\n".join(lines)


def log_chat(user_msg: str, bot_reply: str, source: str):
    file_exists = os.path.exists(LOG_FILE)
    try:
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "source", "user_message", "bot_reply"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), source, user_msg, bot_reply])
    except Exception:
        pass


SYSTEM_INSTRUCTION = """
Bạn là Trợ lý AI Tư vấn Khách hàng của Vinamilk (website: https://www.vinamilk.com.vn/).

Cách trả lời bắt buộc:
1. Trả lời ĐÚNG TRỌNG TÂM câu hỏi của người dùng, viết lại tự nhiên, mạch lạc — KHÔNG chép nguyên văn câu chữ thô từ bảng dữ liệu.
2. Kết hợp khéo léo dữ liệu sản phẩm liên quan từ file doanh nghiệp với kiến thức về sản phẩm, dinh dưỡng và thông tin công bố trên vinamilk.com.vn.
3. Nếu người dùng hỏi về GIÁ (ví dụ "giá sản phẩm socola"): chỉ tập trung liệt kê các sản phẩm liên quan và mức giá của chúng, không lan man dài dòng các mục không hỏi.
4. Nếu người dùng hỏi về DỊ ỨNG / KHÔNG NÊN DÙNG SẢN PHẨM NÀO: chỉ ra rõ các nhóm/sản phẩm chứa thành phần dễ gây dị ứng hoặc cần lưu ý (như đạm sữa, đường lactose, đậu nành, các loại hạt...), giải thích ngắn gọn lý do và khuyên đọc kỹ bảng thành phần/tham khảo bác sĩ khi có tiền sử dị ứng nặng.
5. Khi có nhắc đến sản phẩm cụ thể, mỗi sản phẩm ghi tên trên 1 dòng riêng và gắn đúng link sản phẩm (hoặc https://www.vinamilk.com.vn/) trên 1 dòng riêng để giao diện hiển thị nút mở sản phẩm.
6. Không dùng dấu sao (*), không chèn ký tự trang trí thừa.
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
        "excel_products": len(EXCEL_PRODUCTS),
        "has_gemini_key": bool(GEMINI_API_KEY),
    }


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest):
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")

    q_norm = normalize_text(user_message)
    intent = detect_intent(q_norm)
    matched = search_relevant_products(user_message, intent=intent, limit=6)

    if GEMINI_API_KEY:
        context_lines = []
        for p in matched:
            context_lines.append(
                f"- Tên: {p['name']} | Nhóm: {p['group']} | Đối tượng: {p['target']} | "
                f"Giá: {p['price']} | Thành phần/Mô tả: {p['ingredient']} | HDSD: {p['usage']} | "
                f"Chi tiết khác: {p['raw_summary']} | Link: {p['url'] or 'https://www.vinamilk.com.vn/'}"
            )

        prompt_text = f"Ý định câu hỏi: {intent}\nCâu hỏi của người dùng: {user_message}"
        if context_lines:
            prompt_text += "\n\n[Dữ liệu sản phẩm liên quan từ file doanh nghiệp]:\n" + "\n".join(context_lines)
        else:
            prompt_text += "\n\n[Không có dòng khớp trực tiếp trong file Excel — hãy trả lời dựa trên kiến thức về Vinamilk / vinamilk.com.vn và kèm link https://www.vinamilk.com.vn/]"

        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            contents = []
            for item in (payload.history or [])[-6:]:
                role = "user" if item.role == "user" else "model"
                if item.text:
                    contents.append(types.Content(role=role, parts=[types.Part.from_text(text=item.text)]))

            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)]))

            for model_name in MODEL_CANDIDATES:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
                            temperature=0.35,
                            max_output_tokens=1000,
                        ),
                    )
                    reply_text = (response.text or "").strip()
                    if reply_text:
                        log_chat(user_message, reply_text, model_name)
                        return {"reply": reply_text, "model": model_name, "intent": intent}
                except Exception:
                    continue
        except Exception:
            pass

    fallback_text = build_focused_fallback(user_message, intent=intent, matched=matched)
    log_chat(user_message, fallback_text, f"fallback-{intent}")
    return {"reply": fallback_text, "model": f"fallback-{intent}", "intent": intent}