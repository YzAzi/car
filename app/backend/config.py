from __future__ import annotations

from pathlib import Path
from typing import Optional
import os


class Settings:
	"""
	后端配置（可通过环境变量覆盖）。
	"""
	# 权重与标签路径
	weights_path: Path = Path(os.getenv("MODEL_WEIGHTS", "checkpoints/best_mobilenetv3.pth"))
	labels_path: Path = Path(os.getenv("LABELS_PATH", "app/backend/utils/labels.json"))

	# 模型与图像参数
	model_variant: str = os.getenv("MODEL_VARIANT", "large")
	image_size: int = int(os.getenv("IMAGE_SIZE", "224"))

	# 设备
	device: Optional[str] = os.getenv("DEVICE")  # "cuda", "cpu", 或留空自动选择

	# 服务参数
	host: str = os.getenv("HOST", "0.0.0.0")
	port: int = int(os.getenv("PORT", "8000"))


settings = Settings()


