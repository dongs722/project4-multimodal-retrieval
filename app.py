import io
import json
import base64
from pathlib import Path
from typing import List, Dict

import numpy as np
from fastapi.responses import FileResponse
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clip import CLIP

BASE = Path(__file__).resolve().parent
DEMO = BASE / "demo_data"

app = FastAPI(title="Multimodal Retrieval")
templates = Jinja2Templates(directory=str(BASE / "templates"))

# ---------- 加载模型与图库 ----------
print("Loading CLIP model...")
model = CLIP()
print("Model loaded.")


def load_gallery() -> List[Dict]:
    """从 demo_data/cases.json 加载图库。"""
    cases_path = DEMO / "cases.json"
    rows = []
    if cases_path.exists():
        with open(cases_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            cases = data.get("gallery") or data.get("cases") or data.get("items") or []
        else:
            cases = data

        for c in cases:
            img = c.get("image") or c.get("img") or c.get("path")
            if img and not Path(img).is_absolute():
                img = str(DEMO / img)
            rows.append({
                "img": img,
                "text": c.get("text") or c.get("caption") or "",
                "caption": c.get("caption") or c.get("text") or "",
                "headline": c.get("headline", ""),
                "url": c.get("url", ""),
                "article_id": c.get("article_id") or c.get("id", ""),
            })
    else:
        import csv
        csv_path = DEMO / "data.csv"
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img = row.get("image") or row.get("img") or row.get("path")
                if img and not Path(img).is_absolute():
                    img = str(DEMO / img)
                rows.append({
                    "img": img,
                    "text": row.get("text") or row.get("caption") or "",
                    "caption": row.get("caption") or row.get("text") or "",
                    "headline": row.get("headline", ""),
                    "url": row.get("url", ""),
                    "article_id": row.get("article_id") or row.get("id", ""),
                })
    return rows


gallery = load_gallery()
print(f"Gallery rows: {len(gallery)}")

# 预计算特征
img_features = []
text_features = []
valid_rows = []
for row in gallery:
    try:
        img_path = row["img"]
        if not img_path or not Path(img_path).exists():
            continue
        img_feat = model.encode_image(img_path)[0]
        text_feat = model.encode_text(row["text"])[0]
        img_features.append(img_feat)
        text_features.append(text_feat)
        valid_rows.append(row)
    except Exception as e:
        print("skip row:", row.get("img"), e)

gallery = valid_rows
img_features = np.stack(img_features, axis=0) if img_features else np.zeros((0, 512), dtype="float32")
text_features = np.stack(text_features, axis=0) if text_features else np.zeros((0, 512), dtype="float32")
print(f"Valid gallery rows: {len(gallery)}")


# ---------- 工具函数 ----------
def score_chart(scores: np.ndarray, top_index: int) -> str:
    """画柱状图，返回 base64 PNG。"""
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = ["#1f77b4" if i == top_index else "#a6bddb" for i in range(len(scores))]
    ax.bar(range(len(scores)), scores, color=colors)
    ax.set_xlabel("Gallery row")
    ax.set_ylabel("Score")
    ax.set_xticks(range(len(scores)))
    ax.set_xticklabels([str(i + 1) for i in range(len(scores))], fontsize=8)
    ax.set_title("Match scores")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def top_results(scores: np.ndarray, k: int = 5):
    order = model.rank(scores)[:k]
    out = []
    for idx in order:
        idx = int(idx)
        row = gallery[idx]
        out.append({
            "index": idx + 1,
            "score": float(scores[idx]),
            "img": row["img"],
            "caption": row.get("caption") or row.get("text", ""),
            "headline": row.get("headline", ""),
            "url": row.get("url", ""),
            "article_id": row.get("article_id", ""),
        })
    return out


# ---------- 路由 ----------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"gallery_size": len(gallery)},
    )


@app.post("/search/text")
async def search_text(query: str = Form(...)):
    q_feat = model.encode_text(query)[0]
    scores = img_features @ q_feat
    top = top_results(scores, k=5)
    chart = score_chart(scores, int(model.rank(scores)[0]))
    return JSONResponse({
        "mode": "text_to_image",
        "query": query,
        "top": top,
        "chart": chart,
        "all_scores": [float(s) for s in scores],
    })


@app.post("/search/image")
async def search_image(file: UploadFile = File(...)):
    data = await file.read()
    tmp_path = BASE / "_upload_tmp.jpg"
    with open(tmp_path, "wb") as f:
        f.write(data)
    try:
        q_feat = model.encode_image(str(tmp_path))[0]
        scores = text_features @ q_feat
        top = top_results(scores, k=5)
        chart = score_chart(scores, int(model.rank(scores)[0]))
    finally:
        tmp_path.unlink(missing_ok=True)
    return JSONResponse({
        "mode": "image_to_text",
        "top": top,
        "chart": chart,
        "all_scores": [float(s) for s in scores],
    })


@app.get("/image")
async def get_image(path: str):
    p = Path(path)
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(p))