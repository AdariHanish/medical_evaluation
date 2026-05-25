from __future__ import annotations
import os
import threading
import time
from loguru import logger
class EmbeddingManager:
    def __init__(
        self,
        db_path: str,
        refresh_callback,
        poll_interval: float = 5.0,
    ) -> None:
        self._db_path = db_path
        self._callback = refresh_callback
        self._poll_interval = poll_interval
        self._last_mtime: float = self._get_mtime()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
    def start_watching(self) -> None:
        self._thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
            name="EmbeddingWatcher",
        )
        self._thread.start()
        logger.info(
            f"EmbeddingManager watching '{self._db_path}' "
            f"every {self._poll_interval}s"
        )
    def stop_watching(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("EmbeddingManager stopped")
    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self._poll_interval)
            current_mtime = self._get_mtime()
            if current_mtime != self._last_mtime:
                self._last_mtime = current_mtime
                logger.info(
                    "DB file change detected — "
                    "triggering embedding refresh..."
                )
                threading.Thread(
                    target=self._safe_refresh,
                    daemon=True,
                    name="EmbeddingRefresh",
                ).start()
    def _safe_refresh(self) -> None:
        try:
            self._callback()
        except Exception as exc:
            logger.error(f"Embedding refresh failed: {exc}")
    def _get_mtime(self) -> float:
        try:
            return os.path.getmtime(self._db_path)
        except OSError:
            return 0.0
