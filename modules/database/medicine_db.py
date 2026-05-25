from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
from loguru import logger
class MedicineDatabase:
    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._medicines: list[dict] = []
        self._idx: dict[str, dict] = {}
        self._load()
    def reload(self) -> None:
        self._load()
    def get_all(self) -> list[dict]:
        return list(self._medicines)
    def get_by_id(self, medicine_id: str) -> Optional[dict]:
        return self._idx.get(medicine_id)
    def add(self, medicine: dict) -> bool:
        med_id = medicine.get("id")
        if not med_id:
            logger.error("Cannot add medicine without an 'id' field")
            return False
        if med_id in self._idx:
            logger.warning(
                f"Medicine '{med_id}' already exists"
            )
            return False
        self._medicines.append(medicine)
        self._idx[med_id] = medicine
        self._save()
        logger.info(
            f"Medicine added: '{medicine.get('brand_name')}' "
            f"(id={med_id})"
        )
        return True
    @property
    def count(self) -> int:
        return len(self._medicines)
    def _load(self) -> None:
        if not self._path.exists():
            logger.warning(
                f"Database file not found: {self._path}. "
                "Starting with empty database."
            )
            self._medicines = []
            self._idx = {}
            return
        try:
            with open(self._path, encoding="utf-8") as fh:
                data = json.load(fh)
            self._medicines = data.get("medicines", [])
            self._idx = {m["id"]: m for m in self._medicines}
            logger.info(
                f"Database loaded: {self.count} medicines "
                f"from {self._path}"
            )
        except Exception as exc:
            logger.error(f"Failed to load database: {exc}")
            self._medicines = []
            self._idx = {}
    def _save(self) -> None:
        try:
            with open(self._path, "w", encoding="utf-8") as fh:
                json.dump(
                    {"medicines": self._medicines},
                    fh,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as exc:
            logger.error(f"Failed to save database: {exc}")
