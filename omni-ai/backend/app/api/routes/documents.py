import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.rate_limit import rate_limit
from app.database.db import get_db
from app.models.document import Document
from app.models.user import User
from app.rag import pipeline
from app.rag.chunking import STRATEGIES, chunk_text
from app.rag.loaders import SUPPORTED_EXTENSIONS
from app.rag.vectorstore import get_vector_store
from app.schemas.rag import ChunkPreviewRequest, DocumentOut

log = logging.getLogger("omniai.documents")
router = APIRouter(prefix="/documents", tags=["documents"])


def _validate_strategy(strategy: str) -> None:
    if strategy not in STRATEGIES:
        raise HTTPException(422, f"strategy must be one of {list(STRATEGIES)}")


@router.get("/strategies")
def strategies(user: User = Depends(rate_limit)) -> dict:
    return STRATEGIES


@router.post("/upload", response_model=list[DocumentOut], status_code=202)
async def upload(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    strategy: str = Form("recursive"),
    chunk_size: int = Form(800, ge=100, le=4000),
    overlap: int = Form(120, ge=0, le=1000),
    ocr: bool = Form(True),
    user: User = Depends(rate_limit),
    db: Session = Depends(get_db),
) -> list[Document]:
    """Saves the file, returns immediately (202), and ingests in a BACKGROUND task.
    The UI polls GET /documents until status becomes 'ready'."""
    _validate_strategy(strategy)
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    created: list[Document] = []

    for f in files:
        original = Path(f.filename or "upload").name  # strips any path -> blocks ../../ tricks
        ext = Path(original).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"{original}: type {ext or '(none)'} not supported. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

        user_dir = settings.upload_dir / str(user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        stored = user_dir / f"{uuid.uuid4().hex}{ext}"  # never trust the client's filename on disk

        size = 0
        with stored.open("wb") as out:
            while chunk := await f.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    out.close()
                    stored.unlink(missing_ok=True)
                    raise HTTPException(413, f"{original} is larger than {settings.max_upload_mb} MB")
                out.write(chunk)

        doc = Document(user_id=user.id, filename=original, stored_path=str(stored), strategy=strategy)
        db.add(doc)
        db.commit()
        created.append(doc)
        background.add_task(
            pipeline.ingest_document, doc.id, user.id, str(stored), original, strategy, chunk_size, overlap, ocr
        )
    return created


@router.post("/load-sample", response_model=DocumentOut, status_code=202)
def load_sample(background: BackgroundTasks, user: User = Depends(rate_limit), db: Session = Depends(get_db)) -> Document:
    src = pipeline.sample_doc_path()
    if not src.exists():
        raise HTTPException(404, "Sample document missing")
    doc = Document(user_id=user.id, filename=src.name, stored_path=str(src), strategy="recursive")
    db.add(doc)
    db.commit()
    background.add_task(pipeline.ingest_document, doc.id, user.id, str(src), src.name, "recursive", 600, 100, False)
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(user: User = Depends(rate_limit), db: Session = Depends(get_db)) -> list[Document]:
    return list(db.scalars(select(Document).where(Document.user_id == user.id).order_by(Document.id.desc())))


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: int, user: User = Depends(rate_limit), db: Session = Depends(get_db)) -> None:
    doc = db.get(Document, doc_id)
    if not doc or doc.user_id != user.id:  # authorization: only the owner can delete
        raise HTTPException(404, "Document not found")
    get_vector_store().delete_document(user.id, doc_id)
    if "samples" not in doc.stored_path:
        Path(doc.stored_path).unlink(missing_ok=True)
    db.delete(doc)
    db.commit()


@router.post("/chunk-preview")
def chunk_preview(body: ChunkPreviewRequest, user: User = Depends(rate_limit)) -> dict:
    """Teaching tool: see how each chunking strategy splits the same text."""
    _validate_strategy(body.strategy)
    chunks = chunk_text(body.text, body.strategy, body.chunk_size, body.overlap)
    return {
        "strategy": body.strategy,
        "n_chunks": len(chunks),
        "avg_chars": round(sum(map(len, chunks)) / len(chunks)) if chunks else 0,
        "chunks": chunks,
    }
