from __future__ import annotations
import io
import os
import sys
import base64
import tempfile
from contextlib import asynccontextmanager
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from PIL import Image
from config import settings
from core.models import ExtractionResponse, MedicineAddRequest, TextExtractionRequest
from core.pipeline import MedicineExtractionPipeline
os.makedirs("logs", exist_ok=True)
logger.remove()
logger.add(sys.stdout, level="INFO", colorize=True, format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan> | <level>{message}</level>")
logger.add("logs/app.log", level="DEBUG", rotation="50 MB", retention="14 days", compression="zip")
_pipeline: MedicineExtractionPipeline | None = None
def get_pipeline() -> MedicineExtractionPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not ready. Please try again shortly.")
    return _pipeline
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    _pipeline = MedicineExtractionPipeline()
    print("\n" + "═" * 60)
    print("APPLICATION FULLY LOADED AND READY!")
    print("API Dashboard: http://localhost:8000/docs")
    print("═" * 60 + "\n")
    yield
    if _pipeline:
        _pipeline.shutdown()
    logger.info("Shutdown complete")
app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, lifespan=lifespan, docs_url="/docs", redoc_url="/redoc")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
@app.post("/api/v1/extract/text", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_text(body: TextExtractionRequest, pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> ExtractionResponse:
    try:
        return pipeline.process_text(body.prescription_text)
    except Exception as exc:
        logger.exception(f"Text extraction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}")
@app.post("/api/v1/extract/image", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_image(file: UploadFile = File(...), pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> ExtractionResponse:
    allowed_types = {"image/jpeg", "image/jpg", "image/png"}
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: '{file.content_type}'. Allowed: JPG, PNG.")
    try:
        data = await file.read()
        return pipeline.process_image(data)
    except Exception as exc:
        logger.exception(f"Image extraction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Image processing failed: {exc}")
@app.post("/api/v1/extract/pdf", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_pdf(file: UploadFile = File(...), pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> ExtractionResponse:
    is_pdf_ext = file.filename.lower().endswith(".pdf")
    if file.content_type != "application/pdf" and not is_pdf_ext:
        raise HTTPException(status_code=400, detail="Only PDF files are accepted at this endpoint.")
    data = await file.read()
    tmp_path: str = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return pipeline.process_pdf(tmp_path)
    except Exception as exc:
        logger.exception(f"PDF extraction error: {exc}")
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
@app.post("/api/v1/extract/base64", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_base64(image_base64: str = Form(...), pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> ExtractionResponse:
    try:
        b64 = image_base64.split(",")[-1]
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes))
        return pipeline.process_image(img)
    except Exception as exc:
        logger.exception(f"Base64 extraction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Base64 processing failed: {exc}")
@app.get("/api/v1/medicines", tags=["Database"])
async def list_medicines(limit: int = 20, offset: int = 0, pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> dict:
    all_meds = pipeline.db.get_all()
    return {"total": len(all_meds), "limit": limit, "offset": offset, "medicines": all_meds[offset: offset + limit]}
@app.get("/api/v1/medicines/{medicine_id}", tags=["Database"])
async def get_medicine(medicine_id: str, pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> dict:
    med = pipeline.db.get_by_id(medicine_id)
    if not med:
        raise HTTPException(status_code=404, detail=f"Medicine '{medicine_id}' not found.")
    return med
@app.post("/api/v1/medicines", tags=["Database"])
async def add_medicine(body: MedicineAddRequest, pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> dict:
    ok = pipeline.db.add(body.model_dump())
    if not ok:
        raise HTTPException(status_code=409, detail=f"Medicine '{body.id}' already exists.")
    pipeline.force_refresh()
    return {"status": "success", "message": f"'{body.brand_name}' added and embeddings refreshed.", "id": body.id}
@app.post("/api/v1/database/reload", tags=["Database"])
async def reload_database(pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> dict:
    pipeline.force_refresh()
    return {"status": "success", "medicine_count": pipeline.db.count, "message": "Database reloaded and embeddings refreshed."}
@app.get("/api/v1/health", tags=["System"])
async def health(pipeline: MedicineExtractionPipeline = Depends(get_pipeline)) -> dict:
    return {
        "status": "healthy", "version": settings.APP_VERSION,
        "components": {
            "ocr_engine": pipeline.ocr.primary_engine,
            "vector_backend": "milvus+memory" if pipeline.matcher.vector._milvus_ok else "in_memory",
            "database": {"status": "ok", "medicine_count": pipeline.db.count, "path": settings.MEDICINE_DB_PATH},
            "ner": "active", "hybrid_matcher": "active", "embedding_watcher": "active"
        }
    }
@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"name": settings.APP_NAME, "version": settings.APP_VERSION, "docs": "/docs", "health": "/api/v1/health"}
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=settings.DEBUG, log_level="info")
