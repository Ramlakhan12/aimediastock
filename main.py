from fastapi import FastAPI, HTTPException, Query
from google.cloud import storage
from datetime import timedelta
import psycopg2, os
from dotenv import load_dotenv
from vertexai.vision_models import MultiModalEmbeddingModel
import vertexai


load_dotenv()

app = FastAPI()
PROJECT_ID = os.getenv("PROJECT_ID")

def get_db():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        database="marketplace", user="postgres",
        password=os.getenv("DB_PASSWORD")
    )

# ── Endpoint 1: Search images ─────────────────────────────
# @app.get("/api/search")
# def search(q: str = Query(""), category: str = Query("")):
#     conn = get_db()
#     cur = conn.cursor()
#     query = """
#         SELECT id, title, category, tags, thumbnail_url, watermarked_url
#         FROM assets WHERE status = 'published'
#     """
#     params = []
#     if q:
#         query += " AND (title ILIKE %s OR %s = ANY(tags))"
#         params.extend([f"%{q}%", q.lower()])
#     if category:
#         query += " AND category = %s"
#         params.append(category)
#     query += " LIMIT 20"
#     cur.execute(query, params)
#     rows = cur.fetchall()
#     return [{"id":r[0],"title":r[1],"category":r[2],
#              "tags":r[3],"thumbnail":r[4],"preview":r[5]}
#             for r in rows]



vertexai.init(project=PROJECT_ID, location="asia-south1")
embed_model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")

@app.get("/api/search")
def search(
    q: str = Query(""),
    category: str = Query(""),
    mode: str = Query("hybrid")   # hybrid | keyword | vector
):
    conn = get_db()
    cur  = conn.cursor()

    if mode == "keyword" or not q:
        # Simple keyword search — same as before
        cur.execute("""
            SELECT id, title, category, tags,
                   thumbnail_url, watermarked_url
            FROM assets
            WHERE status = 'published'
            AND (%s = '' OR %s = ANY(tags)
                 OR title ILIKE %s)
            AND (%s = '' OR category = %s)
            LIMIT 20
        """, (q, q.lower(), f"%{q}%", category, category))

    else:
        # Vector search — convert query to embedding
        result         = embed_model.get_embeddings(contextual_text=q)
        query_embedding = result.text_embedding

        cur.execute("""
            SELECT id, title, category, tags,
                   thumbnail_url, watermarked_url
            FROM assets
            WHERE status = 'published'
            AND embedding IS NOT NULL
            AND (%s = '' OR category = %s)
            ORDER BY embedding <=> %s::vector
            LIMIT 20
        """, (category, category, query_embedding))

    rows = cur.fetchall()
    return [
        {
            "id":        str(r[0]),
            "title":     r[1],
            "category":  r[2],
            "tags":      r[3],
            "thumbnail": r[4],
            "preview":   r[5]
        }
        for r in rows
    ]

# ── Endpoint 2: Asset detail ──────────────────────────────
@app.get("/api/assets/{asset_id}")
def get_asset(asset_id: str):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM assets WHERE id=%s", (asset_id,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    return {"id":row[0],"title":row[1],"category":row[2],
            "tags":row[3],"thumbnail":row[4],"preview":row[5]}

# ── Endpoint 3: Generate signed download URL ──────────────
@app.get("/api/download/{asset_id}")
def download(asset_id: str):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT original_gcs_key FROM assets WHERE id=%s",(asset_id,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    # Generate 15-minute signed URL
    gcs = storage.Client()
    bucket = gcs.bucket(f"{PROJECT_ID}-originals")
    blob = bucket.blob(row[0])
    url = blob.generate_signed_url(expiration=timedelta(minutes=15), method="GET")
    return {"download_url": url, "expires_in": "15 minutes"}