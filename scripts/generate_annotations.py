"""
Генерирует шаблон разметки data/annotations/reference_summaries.json.
Поле reference_summary нужно заполнить вручную (50 новостей).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import json
from collections import defaultdict
from database.database import SessionLocal
from database.repository import NewsRepository

db = SessionLocal()
all_news = NewsRepository(db).get_all(limit=2000)
db.close()

candidates = [n for n in all_news if n.text and len(n.text) > 200]

by_source = defaultdict(list)
for n in candidates:
    by_source[n.source].append(n)

selected = []
per_source = max(1, 50 // len(by_source))
for src, news_items in by_source.items():
    selected.extend(news_items[:per_source])
selected = selected[:50]

out = []
for n in selected:
    out.append({
        "news_id": n.id,
        "source": n.source,
        "published_at": str(n.published_at)[:16],
        "title": (n.title or "")[:120],
        "full_text": n.text[:600],
        # ↓ Заполнить вручную: 1-2 предложения, самая суть новости
        "reference_summary": "",
    })

out_path = ROOT / "data" / "annotations" / "reference_summaries.json"
out_path.parent.mkdir(parents=True, exist_ok=True)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"Created: {out_path}")
print(f"Records: {len(out)}")
print()
for item in out[:5]:
    nid = item["news_id"]
    src = item["source"]
    txt = item["full_text"][:70]
    print(f"  ID {nid} [{src}]: {txt}...")
