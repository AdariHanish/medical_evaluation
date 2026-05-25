from __future__ import annotations
import io
from pathlib import Path
from typing import Union
import numpy as np
from PIL import Image
from loguru import logger
from .image_preprocessor import ImagePreprocessor
class OCREngine:
    def __init__(
        self,
        engine: str = "easyocr",
        languages: list[str] | None = None,
    ):
        self.primary_engine = engine
        self.languages = languages or ["en"]
        self.preprocessor = ImagePreprocessor()
        self._easy_reader = None
        self._tesseract = None
        self._init_engines()
    def _init_engines(self) -> None:
        if self.primary_engine == "easyocr":
            self._easy_reader = self._try_easyocr()
            if self._easy_reader is None:
                logger.warning(
                    "EasyOCR unavailable — switching to Tesseract"
                )
                self.primary_engine = "tesseract"
        if self.primary_engine == "tesseract":
            self._tesseract = self._try_tesseract()
            if self._tesseract is None:
                logger.error(
                    "Neither EasyOCR nor Tesseract available. "
                    "OCR will return empty results."
                )
    def _try_easyocr(self):
        try:
            import easyocr
            reader = easyocr.Reader(
                self.languages, gpu=False, verbose=False
            )
            logger.info("EasyOCR initialised successfully")
            return reader
        except Exception as exc:
            logger.warning(f"EasyOCR init failed: {exc}")
            return None
    def _try_tesseract(self):
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            logger.info("Tesseract initialised successfully")
            return pytesseract
        except Exception as exc:
            logger.warning(f"Tesseract init failed: {exc}")
            return None
    def extract(
        self,
        source: Union[str, bytes, Image.Image],
    ) -> dict:
        image = self._load_image(source)
        processed, prep_report = self.preprocessor.preprocess(image)
        result = self._run_ocr(processed)
        result["preprocessing_applied"] = True
        result["preprocessing_steps"] = prep_report.get("steps", [])
        return result
    def extract_from_pdf(self, pdf_path: str) -> dict:
        try:
            from pdf2image import convert_from_path
            pages = convert_from_path(pdf_path, dpi=300)
            logger.info(f"PDF has {len(pages)} page(s): {pdf_path}")
            all_texts: list[str] = []
            all_confidences: list[float] = []
            for i, page in enumerate(pages):
                result = self.extract(page)
                all_texts.append(f"[PAGE {i + 1}]\n{result['text']}")
                all_confidences.append(result["confidence"])
            return {
                "text": "\n\n".join(all_texts),
                "confidence": float(np.mean(all_confidences))
                if all_confidences else 0.0,
                "engine": "pdf_multipage",
                "page_count": len(pages),
                "preprocessing_applied": True,
                "preprocessing_steps": ["pdf_to_image"],
            }
        except Exception as exc:
            logger.error(f"PDF extraction failed: {exc}")
            raise ValueError(f"PDF processing error: {exc}")
    def _load_image(
        self,
        source: Union[str, bytes, Image.Image],
    ) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, bytes):
            return Image.open(io.BytesIO(source)).convert("RGB")
        if isinstance(source, str):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {source}")
            if path.suffix.lower() == ".pdf":
                from pdf2image import convert_from_path
                pages = convert_from_path(str(path), dpi=300)
                if not pages:
                    raise ValueError(f"PDF produced no pages: {source}")
                return pages[0].convert("RGB")
            return Image.open(path).convert("RGB")
        raise TypeError(f"Unsupported source type: {type(source)}")
    def _run_ocr(self, image: Image.Image) -> dict:
        if self.primary_engine == "easyocr" and self._easy_reader:
            try:
                return self._run_easyocr(image)
            except Exception as exc:
                logger.warning(f"EasyOCR runtime error: {exc}")
        if self._tesseract:  # Fallback: Tesseract
            try:
                return self._run_tesseract(image)
            except Exception as exc:
                logger.warning(f"Tesseract runtime error: {exc}")
        logger.error("All OCR engines failed")
        return {
            "text": "",
            "confidence": 0.0,
            "engine": "none",
        }
    def _run_easyocr(self, image: Image.Image) -> dict:
        arr = np.array(image)
        results = self._easy_reader.readtext(arr, detail=1)
        words: list[str] = []
        confidences: list[float] = []
        for _bbox, text, conf in results:
            if conf > 0.05 and str(text).strip():
                words.append(str(text).strip())
                confidences.append(float(conf))
        return {
            "text": " ".join(words),
            "confidence": float(np.mean(confidences)) * 100
            if confidences else 0.0,
            "engine": "easyocr",
        }
    def _run_tesseract(self, image: Image.Image) -> dict:
        import pytesseract
        data = pytesseract.image_to_data(
            image,
            config="--oem 3 --psm 6",
            output_type=pytesseract.Output.DICT,
        )
        words: list[str] = []
        confidences: list[float] = []
        for word, conf in zip(data["text"], data["conf"]):
            c = int(conf)
            if c > 0 and str(word).strip():
                words.append(str(word).strip())
                confidences.append(float(c))
        return {
            "text": " ".join(words),
            "confidence": float(np.mean(confidences))
            if confidences else 0.0,
            "engine": "tesseract",
        }
