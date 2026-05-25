from __future__ import annotations
import cv2
import numpy as np
from PIL import Image
from loguru import logger
class ImagePreprocessor:
    def preprocess(
        self,
        image: Image.Image,
    ) -> tuple[Image.Image, dict]:
        report: dict = {
            "original_size": image.size,
            "original_mode": image.mode,
            "steps": [],
        }
        if image.mode != "RGB":
            image = image.convert("RGB")
            report["steps"].append("convert_to_rgb")
        arr = np.array(image)
        arr = self._deskew(arr)
        report["steps"].append("deskew")
        arr = cv2.fastNlMeansDenoisingColored(
            arr, None, 10, 10, 7, 21
        )
        report["steps"].append("denoise")
        arr = self._clahe(arr)
        report["steps"].append("clahe")
        arr = self._adaptive_threshold(arr)
        report["steps"].append("adaptive_threshold")
        result = Image.fromarray(arr)
        report["final_size"] = result.size
        return result, report
    def _deskew(self, arr: np.ndarray) -> np.ndarray:
        try:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(
                edges, 1, np.pi / 180, threshold=200
            )
            if lines is None:
                return arr
            angles = []
            for line in lines[:20]:
                rho, theta = line[0]
                angle = (theta - np.pi / 2) * 180 / np.pi
                if abs(angle) < 15:
                    angles.append(angle)
            if not angles:
                return arr
            median_angle = float(np.median(angles))
            if abs(median_angle) < 0.5:
                return arr
            h, w = arr.shape[:2]
            M = cv2.getRotationMatrix2D(
                (w / 2, h / 2), median_angle, 1.0
            )
            return cv2.warpAffine(
                arr, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except Exception as exc:
            logger.debug(f"Deskew skipped (non-critical): {exc}")
            return arr
    def _clahe(self, arr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        enhanced = cv2.merge((l_ch, a_ch, b_ch))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    def _adaptive_threshold(self, arr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
