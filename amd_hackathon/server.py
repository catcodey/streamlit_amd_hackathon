# server.py
import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv

# Load .env before any app modules that read GROQ_API_KEY
_root = Path(__file__).resolve().parent.parent
load_dotenv(_root / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingest_service import run_ingest_pipeline, save_uploaded_pdf
from retriever import RAGEngine
from speech import transcribe_audio

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

app = FastAPI(title="Field Service Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGEngine()

os.makedirs("static", exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("store/images", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# NOTE: static UI removed — use the Streamlit app instead of serving index.html
# Removed mounting of the `static` directory and manual UI files.


class ChatRequest(BaseModel):
    message: str


@app.get("/")
async def serve_ui():
    return {"message": "API running. The UI has moved to Streamlit. Run: `streamlit run amd_hackathon/streamlit_app.py`"}


@app.get("/api/status")
async def status():
    return {
        "indexed": rag.is_ready,
        "children": len(rag.child_ids) if rag.is_ready else 0,
        "tables": len(rag.tables_db),
    }


@app.post("/api/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF manual.")

    try:
        content = await file.read()
        pdf_path = save_uploaded_pdf(content, file.filename)
        result = run_ingest_pipeline(pdf_path)

        global rag
        rag = RAGEngine()

        return {**result, "indexed": rag.is_ready}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    try:
        answer, images, tables, expanded_query, follow_ups = rag.generate_answer(
            request.message
        )
        return {
            "status": "success",
            "answer": answer,
            "images": images,
            "tables": tables,
            "expanded_query": expanded_query,
            "follow_up_queries": follow_ups,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/speech")
async def speech_endpoint(file: UploadFile = File(...)):
    """
    Receives a WAV audio file from the browser, saves it, transcribes it with
    Whisper, and returns the transcript for the chat pipeline.
    """
    if not file.filename or not file.filename.lower().endswith((".wav", ".webm", ".ogg", ".mp4", ".m4a")):
        raise HTTPException(status_code=400, detail="Upload a WAV audio file.")

    try:
        wav_bytes = await file.read()
        result = transcribe_audio(wav_bytes, file.filename)
        print ("RESULT TEXT: ",result["transcript"])
        answer, images, tables, expanded_query, follow_ups = rag.generate_answer(
                    result["transcript"]
                )
        return {
            "status": "success",
            "answer": answer,
            "images": images,
            "tables": tables,
            "expanded_query": expanded_query,
            "follow_up_queries": follow_ups,
            "transcript": result["transcript"],
            "saved_path": result["saved_path"],
            "filename": result["filename"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/vision")
async def vision_endpoint(file: UploadFile = File(...)):
    allowed = (".jpg", ".jpeg", ".png", ".webp")
    if not file.filename or not file.filename.lower().endswith(allowed):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG field photo.")

    try:
        ext = os.path.splitext(file.filename)[1] or ".jpg"
        save_name = f"field_{uuid.uuid4().hex[:8]}{ext}"
        save_path = os.path.join("uploads", save_name)
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        result = rag.answer_from_image(save_path)
        return {"status": "success", **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)