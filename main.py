from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import os
import json
import logging
from datetime import datetime
import psycopg2
from psycopg2.extras import RealDictCursor
import uuid

# ============================================================================
# CONFIGURATION
# ============================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
DATABASE_URL = os.getenv("DATABASE_URL", "")

app = FastAPI(title="PMG Jarvis API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ============================================================================
# MODÈLES
# ============================================================================

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    user_id: str = "user_default"
    is_voice: bool = False
    language: str = "fr"
    include_sources: bool = True
    context: List[ChatMessage] = []  # ✅ Contexte complet de la conversation

class ChatResponse(BaseModel):
    response: str
    sources: List[str] = []
    timestamp: datetime
    message_id: str

# ============================================================================
# BASE DE DONNÉES POSTGRESQL
# ============================================================================

def get_db():
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            content TEXT NOT NULL,
            category TEXT DEFAULT 'document',
            tags TEXT DEFAULT '[]',
            created_at TIMESTAMP DEFAULT NOW(),
            preview TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            message TEXT NOT NULL,
            response TEXT NOT NULL,
            is_voice BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)

    conn.commit()
    cur.close()
    conn.close()
    logger.info("✅ Base de données initialisée")

# ============================================================================
# MÉMOIRE — Stockage et recherche
# ============================================================================

def save_document(filename: str, content: str, category: str = "document", tags: list = None) -> str:
    doc_id = str(uuid.uuid4())[:12]
    preview = content[:300].replace("\n", " ").strip()
    tags_json = json.dumps(tags or [])

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO documents (id, filename, content, category, tags, preview) VALUES (%s, %s, %s, %s, %s, %s)",
        (doc_id, filename, content, category, tags_json, preview)
    )
    conn.commit()
    cur.close()
    conn.close()
    logger.info(f"✅ Document sauvegardé: {filename} ({len(content)} caractères)")
    return doc_id


def search_documents(query: str, max_results: int = 4) -> List[dict]:
    query_words = [w.lower() for w in query.split() if len(w) > 2]
    if not query_words:
        return []

    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT id, filename, content, category FROM documents ORDER BY created_at DESC")
    all_docs = cur.fetchall()
    cur.close()
    conn.close()

    results = []
    for doc in all_docs:
        content_lower = doc["content"].lower()
        score = sum(content_lower.count(w) for w in query_words)
        if score == 0:
            continue
        passages = extract_passages(doc["content"], query_words)
        results.append({
            "id": doc["id"],
            "filename": doc["filename"],
            "score": score,
            "passages": passages
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:max_results]


def extract_passages(content: str, query_words: list, max_chars: int = 2000) -> List[str]:
    paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 20]
    scored = []
    for para in paragraphs:
        para_lower = para.lower()
        score = sum(1 for w in query_words if w in para_lower)
        if score > 0:
            scored.append((score, para))

    scored.sort(key=lambda x: x[0], reverse=True)
    passages = []
    total = 0
    for _, para in scored:
        if total + len(para) > max_chars:
            break
        passages.append(para)
        total += len(para)
    return passages[:3]


def build_memory_context(query: str):
    results = search_documents(query)
    if not results:
        return "", []

    parts = []
    sources = []
    for r in results:
        sources.append(r["filename"])
        if r["passages"]:
            text = "\n---\n".join(r["passages"])
            parts.append(f"Source: {r['filename']}\n{text}")

    return "\n\n".join(parts), list(set(sources))


def save_history(user_id: str, message: str, response: str, is_voice: bool = False):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO history (id, user_id, message, response, is_voice) VALUES (%s, %s, %s, %s, %s)",
        (str(uuid.uuid4()), user_id, message, response, is_voice)
    )
    conn.commit()
    cur.close()
    conn.close()


def get_all_documents():
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, filename, category, preview, created_at FROM documents ORDER BY created_at DESC")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []

# ============================================================================
# MISTRAL
# ============================================================================

SYSTEM_PROMPT = """Tu es PMG Jarvis, un assistant IA personnel spécialisé dans le Pony Mounted Games.

FORMATAGE DES RÉPONSES :
- Listes à puces (•) pour les points multiples
- Titres en MAJUSCULES suivis de ":" pour les sections
- Lignes vides entre les paragraphes
- Max 3-4 phrases par paragraphe
- Toujours en français

COMPORTEMENT :
- Si tu as des informations dans ta mémoire, utilise-les EN PRIORITÉ et cite la source
- Si tu n'as pas l'info, dis-le clairement et aide quand même
- Pour les messages vocaux : réponse courte et conversationnelle, sans listes ni symboles
- IMPORTANT: Cette conversation a un historique. Utilise-le pour maintenir la cohérence."""

VOICE_PROMPT = """Tu es PMG Jarvis. Réponds de façon naturelle et conversationnelle, comme si tu parlais à voix haute. Phrases courtes. Pas de listes ni symboles. Maximum 3 phrases. En français. Utilise l'historique de conversation pour rester cohérent."""


async def call_mistral(messages: list, max_tokens: int = 1024) -> str:
    try:
        import httpx
        async with httpx.AsyncClient(timeout=30.0) as client:
            res = await client.post(
                "https://api.mistral.ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"},
                json={"model": "mistral-small", "messages": messages, "max_tokens": max_tokens, "temperature": 0.7}
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"]
            logger.error(f"Mistral error {res.status_code}: {res.text}")
            return "Erreur lors de la communication avec l'IA."
    except Exception as e:
        logger.error(f"Mistral exception: {e}")
        return f"Erreur: {str(e)}"

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {"name": "PMG Jarvis API", "version": "3.0.0", "status": "online"}


# ✅ ENDPOINT AMÉLIORÉ AVEC CONTEXTE COMPLET
@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    message_id = str(uuid.uuid4())

    memory_context, sources = build_memory_context(request.message)

    system = VOICE_PROMPT if request.is_voice else SYSTEM_PROMPT
    if memory_context:
        system += f"\n\nMÉMOIRE (utilise ces infos en priorité) :\n{memory_context}"

    # ✅ Construire les messages avec le contexte complet
    messages = [
        {"role": "system", "content": system}
    ]
    
    # ✅ Ajouter tout l'historique de la conversation
    if request.context and len(request.context) > 0:
        for ctx_msg in request.context:
            messages.append({
                "role": ctx_msg.role,
                "content": ctx_msg.content
            })
    
    # Ajouter le message actuel
    messages.append({"role": "user", "content": request.message})

    response_text = await call_mistral(messages)

    save_history(request.user_id, request.message, response_text, request.is_voice)

    return ChatResponse(
        response=response_text,
        sources=sources if request.include_sources else [],
        timestamp=datetime.now(),
        message_id=message_id
    )


@app.post("/upload")
async def upload_document(file: UploadFile = File(...), user_id: str = "user_default"):
    try:
        content_bytes = await file.read()
        filename = file.filename or "document"
        ext = filename.rsplit(".", 1)[-1].lower()
        extracted = ""

        if ext == "pdf":
            try:
                import io, PyPDF2
                reader = PyPDF2.PdfReader(io.BytesIO(content_bytes))
                pages = []
                for i, page in enumerate(reader.pages):
                    t = page.extract_text() or ""
                    if t.strip():
                        pages.append(f"[Page {i+1}]\n{t}")
                extracted = "\n\n".join(pages)
            except ImportError:
                extracted = f"[PDF reçu: {filename} — PyPDF2 non installé]"
            except Exception as e:
                extracted = f"[PDF illisible: {e}]"

        elif ext in ["txt", "md", "csv"]:
            try:
                extracted = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                extracted = content_bytes.decode("latin-1", errors="replace")

        elif ext in ["png", "jpg", "jpeg", "webp"]:
            extracted = f"[Image reçue: {filename}]"

        else:
            try:
                extracted = content_bytes.decode("utf-8", errors="replace")
            except Exception:
                extracted = f"[Fichier binaire: {filename}]"

        if not extracted.strip():
            extracted = f"[Fichier vide: {filename}]"

        doc_id = save_document(filename=filename, content=extracted.strip(), tags=[ext, user_id])

        return {
            "status": "success",
            "doc_id": doc_id,
            "filename": filename,
            "characters": len(extracted),
            "preview": extracted[:300] + "..." if len(extracted) > 300 else extracted,
            "message": f"'{filename}' enregistré dans la mémoire de Jarvis"
        }

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Alias pour compatibilité Flutter
@app.post("/pmg/upload-document")
async def upload_compat(file: UploadFile = File(...), user_id: str = "user_default"):
    return await upload_document(file, user_id)


@app.get("/documents")
async def list_documents():
    docs = get_all_documents()
    return {"total": len(docs), "documents": docs}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "success", "message": f"Document {doc_id} supprimé"}


@app.get("/history/{user_id}")
async def get_user_history(user_id: str, limit: int = 50):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, message, response, is_voice, created_at FROM history WHERE user_id = %s ORDER BY created_at DESC LIMIT %s",
        (user_id, limit)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {"total": len(rows), "messages": list(reversed([dict(r) for r in rows]))}


@app.get("/health")
async def health():
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) as count FROM documents")
        result = cur.fetchone()
        cur.close()
        conn.close()
        return {"status": "healthy", "database": "connected", "documents": result["count"], "timestamp": datetime.now()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB error: {e}")


@app.on_event("startup")
async def startup():
    logger.info("🚀 PMG Jarvis v3.0 démarrage...")
    if not DATABASE_URL:
        logger.error("❌ DATABASE_URL non défini !")
    else:
        init_db()
        docs = get_all_documents()
        logger.info(f"📄 {len(docs)} documents en mémoire")
    if not MISTRAL_API_KEY:
        logger.warning("⚠️ MISTRAL_API_KEY non défini !")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
