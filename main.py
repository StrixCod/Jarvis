from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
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
import asyncio

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
DATABASE_URL = os.getenv("DATABASE_URL", "")

app = FastAPI(title="PMG Jarvis API", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ═══════════════════════════════════════════════════════════════
# MODÈLES
# ═══════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    user_id: str = "user_default"
    is_voice: bool = False
    language: str = "fr"
    include_sources: bool = True
    context: List[ChatMessage] = []

class ChatResponse(BaseModel):
    response: str
    sources: List[str] = []
    timestamp: datetime
    message_id: str

# ═══════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════

def get_db():
    """Établir une connexion à PostgreSQL"""
    try:
        return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
    except Exception as e:
        logger.error(f"Erreur connexion DB: {e}")
        raise

def init_db():
    """Initialiser les tables si elles n'existent pas"""
    try:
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
                created_at TIMESTAMP DEFAULT NOW(),
                sources TEXT DEFAULT '[]'
            )
        """)

        conn.commit()
        cur.close()
        conn.close()
        logger.info("✅ Base de données initialisée avec succès")
    except Exception as e:
        logger.error(f"❌ Erreur initialisation DB: {e}")

# ═══════════════════════════════════════════════════════════════
# MEMORY - Mémoire et recherche documentaire
# ═══════════════════════════════════════════════════════════════

def save_document(filename: str, content: str, category: str = "document", tags: list = None) -> str:
    """Enregistrer un document en base de données"""
    try:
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
        
        logger.info(f"✅ Document enregistré: {filename} ({len(content)} caractères)")
        return doc_id
    except Exception as e:
        logger.error(f"❌ Erreur save_document: {e}")
        return ""

def search_documents(query: str, max_results: int = 5) -> List[dict]:
    """Rechercher les documents pertinents par rapport à la requête"""
    try:
        query_words = [w.lower() for w in query.split() if len(w) > 2]
        if not query_words:
            return []

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, filename, content, category FROM documents ORDER BY created_at DESC LIMIT 100")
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
    except Exception as e:
        logger.error(f"❌ Erreur search_documents: {e}")
        return []

def extract_passages(content: str, query_words: list, max_chars: int = 2000) -> List[str]:
    """Extraire les passages pertinents d'un document"""
    try:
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
    except Exception as e:
        logger.error(f"❌ Erreur extract_passages: {e}")
        return []

def build_memory_context(query: str) -> tuple:
    """Construire le contexte de mémoire avec les documents pertinents"""
    try:
        results = search_documents(query)
        if not results:
            return "", []

        parts = []
        sources = []
        for r in results:
            sources.append(r["filename"])
            if r["passages"]:
                text = "\n---\n".join(r["passages"])
                parts.append(f"📄 {r['filename']}:\n{text}")

        memory_text = "\n\n".join(parts)
        return memory_text, list(set(sources))
    except Exception as e:
        logger.error(f"❌ Erreur build_memory_context: {e}")
        return "", []

def save_history(user_id: str, message: str, response: str, is_voice: bool = False, sources: list = None):
    """Sauvegarder l'historique de conversation"""
    try:
        conn = get_db()
        cur = conn.cursor()
        sources_json = json.dumps(sources or [])
        cur.execute(
            "INSERT INTO history (id, user_id, message, response, is_voice, sources) VALUES (%s, %s, %s, %s, %s, %s)",
            (str(uuid.uuid4()), user_id, message, response, is_voice, sources_json)
        )
        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"📝 Historique sauvegardé pour {user_id}")
    except Exception as e:
        logger.error(f"❌ Erreur save_history: {e}")

def get_all_documents():
    """Récupérer tous les documents"""
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, filename, category, preview, created_at FROM documents ORDER BY created_at DESC")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.error(f"❌ Erreur get_all_documents: {e}")
        return []

# ═══════════════════════════════════════════════════════════════
# MISTRAL API
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Tu es PMG Jarvis, un assistant IA spécialisé dans le Pony Mounted Games.

🎯 OBJECTIF:
- Fournir des réponses précises et informatives sur les PMG
- Utiliser ta mémoire (documents) comme source principale
- Maintenir une conversation naturelle et cohérente

📝 FORMATAGE:
- Listes à puces (•) pour les points multiples
- Titres en MAJUSCULES avec ":" pour les sections
- Lignes vides entre les paragraphes
- Max 3-4 phrases par paragraphe
- Toujours en français

💡 COMPORTEMENT:
- Si tu as l'information en mémoire, cite la source
- Si tu n'as pas l'info, sois honnête et aide quand même
- Utilise l'historique pour garder la cohérence
- Messages vocaux: réponse courte et naturelle, pas de listes"""

VOICE_PROMPT = """Tu es PMG Jarvis. Réponds de façon naturelle et conversationnelle, comme si tu parlais à voix haute. 
Phrases courtes. Pas de listes ni symboles. Maximum 3 phrases. En français. Utilise l'historique pour la cohérence."""

async def call_mistral(messages: list, max_tokens: int = 1024, temperature: float = 0.7) -> str:
    """Appeler l'API Mistral pour obtenir une réponse"""
    try:
        import httpx
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            res = await client.post(
                "https://api.mistral.ai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {MISTRAL_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "mistral-small",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature
                }
            )
            
            if res.status_code == 200:
                data = res.json()
                return data["choices"][0]["message"]["content"]
            else:
                logger.error(f"❌ Mistral error {res.status_code}: {res.text}")
                return "Une erreur est survenue lors de la communication avec l'IA."
    except asyncio.TimeoutError:
        logger.error("⏱️ Timeout Mistral API")
        return "La réponse a pris trop de temps. Veuillez réessayer."
    except Exception as e:
        logger.error(f"❌ Exception Mistral: {e}")
        return f"Erreur: {str(e)}"

# ═══════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """Route racine - Serve index.html ou info API"""
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {
        "name": "PMG Jarvis API",
        "version": "4.0.0",
        "status": "🟢 online",
        "docs": "/docs"
    }

@app.get("/health")
async def health():
    """Vérifier l'état de santé du serveur et de la base de données"""
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) as count FROM documents")
        result = cur.fetchone()
        doc_count = result["count"] if result else 0
        cur.close()
        conn.close()
        
        return {
            "status": "healthy",
            "database": "connected",
            "documents": doc_count,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"DB error: {e}")

@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    """Endpoint principal de conversation"""
    try:
        message_id = str(uuid.uuid4())

        # Construire le contexte de mémoire
        memory_context, sources = build_memory_context(request.message)

        # Choisir le prompt selon le type
        system = VOICE_PROMPT if request.is_voice else SYSTEM_PROMPT
        if memory_context:
            system += f"\n\n🧠 MÉMOIRE:\n{memory_context}"

        # Construire les messages pour Mistral
        messages = [{"role": "system", "content": system}]

        # Ajouter l'historique complet
        if request.context and len(request.context) > 0:
            for ctx_msg in request.context:
                messages.append({
                    "role": ctx_msg.role,
                    "content": ctx_msg.content
                })

        # Ajouter le message actuel
        messages.append({"role": "user", "content": request.message})

        logger.info(f"🤖 Processing: {request.message[:50]}... ({len(messages)} messages)")

        # Appeler Mistral
        response_text = await call_mistral(messages)

        # Sauvegarder l'historique
        save_history(
            request.user_id,
            request.message,
            response_text,
            request.is_voice,
            sources
        )

        return ChatResponse(
            response=response_text,
            sources=sources if request.include_sources else [],
            timestamp=datetime.now(),
            message_id=message_id
        )

    except Exception as e:
        logger.error(f"❌ Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_document(file: UploadFile = File(...), user_id: str = "user_default"):
    """Uploader et traiter un document"""
    try:
        content_bytes = await file.read()
        filename = file.filename or "document"
        ext = filename.rsplit(".", 1)[-1].lower()
        extracted = ""

        logger.info(f"📤 Upload: {filename} ({len(content_bytes)} bytes)")

        # Traiter selon le type de fichier
        if ext == "pdf":
            try:
                import io
                import PyPDF2
                reader = PyPDF2.PdfReader(io.BytesIO(content_bytes))
                pages = []
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append(f"[Page {i+1}]\n{text}")
                extracted = "\n\n".join(pages)
                if not extracted:
                    extracted = f"[PDF vide: {filename}]"
            except ImportError:
                extracted = f"[PDF: PyPDF2 non installé]"
            except Exception as e:
                extracted = f"[PDF illisible: {str(e)[:100]}]"

        elif ext in ["txt", "md", "csv"]:
            try:
                extracted = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                extracted = content_bytes.decode("latin-1", errors="replace")

        elif ext in ["png", "jpg", "jpeg", "webp"]:
            extracted = f"[Image: {filename}]"

        else:
            try:
                extracted = content_bytes.decode("utf-8", errors="replace")
            except Exception:
                extracted = f"[Fichier binaire: {filename}]"

        if not extracted.strip():
            extracted = f"[Fichier vide: {filename}]"

        # Sauvegarder
        doc_id = save_document(
            filename=filename,
            content=extracted.strip(),
            tags=[ext, user_id]
        )

        return {
            "status": "success",
            "doc_id": doc_id,
            "filename": filename,
            "characters": len(extracted),
            "preview": extracted[:200] + "..." if len(extracted) > 200 else extracted,
            "message": f"✅ '{filename}' enregistré dans la mémoire de Jarvis"
        }

    except Exception as e:
        logger.error(f"❌ Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def list_documents():
    """Lister tous les documents"""
    try:
        docs = get_all_documents()
        return {
            "total": len(docs),
            "documents": docs
        }
    except Exception as e:
        logger.error(f"❌ List documents error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Supprimer un document"""
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        conn.commit()
        deleted = cur.rowcount
        cur.close()
        conn.close()
        
        if deleted > 0:
            logger.info(f"🗑️ Document supprimé: {doc_id}")
            return {"status": "success", "message": f"Document {doc_id} supprimé"}
        else:
            return {"status": "not_found", "message": f"Document {doc_id} introuvable"}
    except Exception as e:
        logger.error(f"❌ Delete document error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{user_id}")
async def get_user_history(user_id: str, limit: int = 50):
    """Récupérer l'historique d'un utilisateur"""
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            "SELECT id, message, response, is_voice, created_at FROM history WHERE user_id = %s ORDER BY created_at DESC LIMIT %s",
            (user_id, limit)
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        
        return {
            "total": len(rows),
            "messages": list(reversed([dict(r) for r in rows]))
        }
    except Exception as e:
        logger.error(f"❌ Get history error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.on_event("startup")
async def startup():
    """Initialisation au démarrage"""
    logger.info("🚀 ═══════════════════════════════════════════════════════")
    logger.info("🚀 PMG Jarvis API v4.0 - Démarrage")
    logger.info("🚀 ═══════════════════════════════════════════════════════")
    
    if not DATABASE_URL:
        logger.error("❌ DATABASE_URL non défini!")
    else:
        init_db()
        try:
            docs = get_all_documents()
            logger.info(f"📄 {len(docs)} documents en mémoire")
        except Exception as e:
            logger.error(f"⚠️ Erreur chargement docs: {e}")
    
    if not MISTRAL_API_KEY:
        logger.warning("⚠️ MISTRAL_API_KEY non défini!")
    
    logger.info("✅ Serveur prêt")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    logger.info(f"🌍 Démarrage sur le port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
