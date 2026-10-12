"""
Production Configuration for A-PCP System.
Uses pydantic-settings for robust environment variable management.
"""

import os
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration loaded from environment or defaults."""

    # Service & Environment
    ENVIRONMENT: str = Field("development", description="Environment: development, staging, production")
    LOG_LEVEL: str = Field("INFO", description="Logging level: DEBUG, INFO, WARNING, ERROR")
    HOST: str = Field("0.0.0.0", description="Server bind host")
    PORT: int = Field(8000, description="Server bind port")

    # Security
    API_KEY: str = Field("apcp-secret-key-prod", description="API Key for authenticated endpoints")
    API_KEY_ENABLED: bool = Field(False, description="Whether to require X-API-Key header authentication")
    CORS_ORIGINS: List[str] = Field(["*"], description="Allowed CORS origins")

    # Shadow-Mode & Guardrails
    SHADOW_MODE: bool = Field(True, description="Observation-only shadow mode: never alters live packet headers")
    MAX_TELEMETRY_AGE_NS: float = Field(2000.0, description="Max acceptable age of telemetry before discarding (ns)")
    MIN_CONFIDENCE_THRESHOLD: float = Field(0.85, description="Minimum prediction probability required to avoid fallback")
    FALLBACK_PROTOCOL: str = Field("RCP", description="Safe fallback protocol when guardrail trips (RCP / Class 2)")
    FALLBACK_PROTOCOL_CLASS: int = Field(2, description="Safe fallback class index (2: RCP)")

    # RDMA & Hardware Telemetry
    RDMA_DEVICE: str = Field("mlx5_0", description="Target RDMA device name (e.g., mlx5_0, rxe0)")
    RDMA_PORT: int = Field(1, description="RDMA port index")
    NET_INTERFACE: str = Field("eth0", description="Physical ethernet or RoCE interface")
    SYSFS_INFINIBAND_PATH: str = Field("/sys/class/infiniband", description="Path to Linux infiniband sysfs")
    SYSFS_NET_PATH: str = Field("/sys/class/net", description="Path to Linux net sysfs")
    ETHTOOL_ENABLED: bool = Field(True, description="Attempt ethtool stats parsing if available")

    # Observability
    PROMETHEUS_ENABLED: bool = Field(True, description="Expose Prometheus /metrics endpoint")
    AUDIT_BUFFER_SIZE: int = Field(1000, description="Capacity of in-memory rolling audit buffer")

    # Model & Storage
    MODEL_PATH: str = Field("apcp_model.onnx", description="Path to compiled ONNX model")
    META_PATH: str = Field("model_meta.json", description="Path to model metadata file")
    DATASET_PATH: str = Field("apcp_rdma_synthetic_dataset.csv", description="Path to reference dataset")

    class Config:
        env_prefix = "APCP_"
        case_sensitive = False


settings = Settings()
