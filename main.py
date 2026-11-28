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

app = FastAPI(title="Vinamilk Excel Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXCEL_FILE = "VINAMILK.xlsx"
LOG_FILE = "chat_history.csv"


def normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_excel_products(excel_path: str) -> List[dict]:
    """Đọc toàn bộ dữ liệu sản phẩm từ file Excel."""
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
            "extra_fields": [],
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
                match = re.search(r"https?://[^\s)\]]+", val)
                if match:
                    item["url"] = match.group(0).strip()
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
            else:
                item["extra_fields"].append(f"{col}: {val}")

        if not item["name"]:
            for col in df.columns:
                val = str(row[col]).strip()
                if val and not val.startswith("http") and len(val) > 2:
                    item["name"] = val
                    break

        combined_search = " ".join([
            item["name"],
            item["group"],
            item["target"],
            item["price"],
            item["ingredient"],
            item["nutrition"],
            item["usage"],
            " ".join(all_texts),
        ])
        item["norm"] = normalize_text(combined_search)

        if item["name"] or item["norm"]:
            products.append(item)

    return products


EXCEL_PRODUCTS = load_excel_products(EXCEL_FILE)


def is_greeting(q_norm: str) -> bool:
    greetings = {"xin chao", "chao", "chao ban", "hi", "hello", "alo", "hey"}
    return q_norm in greetings or any(q_norm.startswith(g + " ") for g in greetings)


def search_products(query: str, limit: int = 5) -> List[dict]:
    q_norm = normalize_text(query)
    if not EXCEL_PRODUCTS:
        return []
    if not q_norm:
        return EXCEL_PRODUCTS[:limit]

    stop_words = {
        "sua", "vinamilk", "gia", "bao", "nhieu", "loai", "cho", "cua", "tu",
        "van", "hoi", "ve", "cac", "dong", "san", "pham", "muon", "biet",
        "xem", "nao", "gi", "co", "va", "hay", "la", "thi", "toi", "minh", "ban"
    }
    tokens = [t for t in q_norm.split() if len(t) >= 2 and t not in stop_words]
    if not tokens:
        tokens = [t for t in q_norm.split() if len(t) >= 2]

    scored = []
    for prod in EXCEL_PRODUCTS:
        name_norm = normalize_text(prod["name"])
        score = 0

        if q_norm in name_norm:
            score += 10
        elif q_norm in prod["norm"]:
            score += 6

        for tk in tokens:
            if tk in name_norm:
                score += 4
            elif tk in prod["norm"]:
                score += 2

        if score > 0:
            scored.append((score, prod))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:limit]]


def format_products_reply(query: str, matched: List[dict]) -> str:
    if not EXCEL_PRODUCTS:
        return (
            f"Chào bạn, hiện chưa đọc được file {EXCEL_FILE}. "
            "Hãy kiểm tra xem file VINAMILK.xlsx đã nằm cùng thư mục với main.py chưa nhé.\n"
            "https://www.vinamilk.com.vn/"
        )

    if not matched:
        sample_names = ", ".join(p["name"] for p in EXCEL_PRODUCTS[:5] if p["name"])
        msg = (
            f"Chào bạn, mình chưa tìm thấy sản phẩm khớp trực tiếp với \"{query}\" trong file dữ liệu hiện tại."
        )
        if sample_names:
            msg += f"\nMột số sản phẩm có trong dữ liệu: {sample_names}."
        msg += "\nhttps://www.vinamilk.com.vn/"
        return msg

    lines = [f"Chào bạn, dưới đây là thông tin từ file dữ liệu cho \"{query}\":"]
    for p in matched:
        title = p["name"] or f"Sản phẩm #{p['id']}"
        lines.append(title)
        if p["group"]:
            lines.append(f"Nhóm: {p['group']}")
        if p["target"]:
            lines.append(f"Đối tượng sử dụng: {p['target']}")
        if p["price"]:
            lines.append(f"Giá bán tham khảo: {p['price']}")
        if p["ingredient"]:
            lines.append(f"Đặc điểm / Thành phần: {p['ingredient']}")
        if p["nutrition"]:
            lines.append(f"Thông tin dinh dưỡng: {p['nutrition']}")
        if p["usage"]:
            lines.append(f"Hướng dẫn sử dụng: {p['usage']}")

        if not any([p["group"], p["target"], p["price"], p["ingredient"], p["nutrition"], p["usage"]]):
            for ex in p["extra_fields"][:4]:
                lines.append(ex)

        lines.append(p["url"] or "https://www.vinamilk.com.vn/")

    return "\n".join(lines)


def log_chat(user_msg: str, bot_reply: str):
    file_exists = os.path.exists(LOG_FILE)
    try:
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "source", "user_message", "bot_reply"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), "excel-only", user_msg, bot_reply])
    except Exception:
        pass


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
        "mode": "excel-only",
        "excel_file": EXCEL_FILE,
        "excel_exists": os.path.exists(EXCEL_FILE),
        "products_count": len(EXCEL_PRODUCTS),
    }


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest):
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")

    q_norm = normalize_text(user_message)
    if is_greeting(q_norm):
        reply = (
            f"Xin chào! Mình là trợ lý tra cứu sản phẩm Vinamilk (hiện đang có {len(EXCEL_PRODUCTS)} dòng dữ liệu từ {EXCEL_FILE}). "
            "Bạn muốn tìm sản phẩm nào, mức giá hay đối tượng sử dụng nào?"
        )
        log_chat(user_message, reply)
        return {"reply": reply, "mode": "excel-only"}

    matched = search_products(user_message, limit=5)
    reply = format_products_reply(user_message, matched)
    log_chat(user_message, reply)
    return {"reply": reply, "mode": "excel-only", "matched_count": len(matched)}