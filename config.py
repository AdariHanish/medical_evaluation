from pydantic_settings import BaseSettings
class Settings(BaseSettings):
    APP_NAME: str = "Intelligent Medicine Extraction & Matching System"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    EMBEDDING_DIM: int = 384
    OCR_ENGINE: str = "easyocr"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    HIGH_CONFIDENCE: float = 85.0
    MEDIUM_CONFIDENCE: float = 65.0
    LOW_CONFIDENCE: float = 45.0
    MINIMUM_MATCH_SCORE: float = 30.0
    WEIGHT_EXACT: float = 0.40
    WEIGHT_FUZZY: float = 0.35
    WEIGHT_VECTOR: float = 0.25
    VARIANT_EXACT_BONUS: float = 10.0
    VARIANT_MISMATCH_PENALTY: float = 30.0
    FORM_EXACT_BONUS: float = 5.0
    FORM_MISMATCH_PENALTY: float = 15.0
    MEDICINE_DB_PATH: str = "sample_data/medicine_database.json"
    class Config:
        env_file = ".env"
settings = Settings()
