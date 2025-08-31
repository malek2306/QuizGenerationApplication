from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    SERVICE_NAME: str = Field(alias="SERVICE_NAME", default="quiz generation")
    host: str = Field(alias="APP_HOST", default="localhost")
    port: int = Field(alias="APP_PORT", default="8011")
    model_checkpoint_path: str = Field(alias="MODEL_CHECKPOINT_PATH",
                                       default="ml_models/flan_t5_v2_fine_tuned/checkpoint-6410")
    model_onnx_path: str = Field(alias="MODEL_ONNX_PATH", default="ml_models/t5_onnx")

    log_level: str = "debug"
    ALLOWED_CORS_ORIGINS: set = [
        "localhost",
        "127.0.0.1",
        "host.docker.internal",
        "testserver",
    ]

@lru_cache(maxsize=1)
def get_settings():
    return Settings()