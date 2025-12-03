from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
import torch.nn.functional as F
from PIL import Image

from ..utils.transforms import get_inference_transform
from .model import create_mobilenet_v3


class Predictor:
	"""
	封装推理流程（加载权重、预处理、预测 Top-K）。
	"""
	def __init__(
		self,
		weights_path: Optional[Path],
		labels_path: Optional[Path],
		variant: str = "large",
		image_size: int = 224,
		device: Optional[str] = None,
	) -> None:
		self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

		self.labels: List[str] = []
		if labels_path and Path(labels_path).exists():
			with open(labels_path, "r", encoding="utf-8") as f:
				data = json.load(f)
			if isinstance(data, dict) and "labels" in data and isinstance(data["labels"], list):
				self.labels = list(map(str, data["labels"]))
			elif isinstance(data, list):
				self.labels = list(map(str, data))
		# 没有标签文件时至少放一个占位，避免 num_classes=0
		if not self.labels:
			self.labels = ["class_0", "class_1"]

		self.num_classes = len(self.labels)
		self.model = create_mobilenet_v3(num_classes=self.num_classes, variant=variant, pretrained=True)
		self.model.to(self.device).eval()

		if weights_path and Path(weights_path).exists():
			state = torch.load(weights_path, map_location=self.device)
			# 兼容保存为完整 dict 或 state_dict
			if isinstance(state, dict) and "state_dict" in state:
				self.model.load_state_dict(state["state_dict"], strict=False)
			else:
				self.model.load_state_dict(state, strict=False)

		self.transform = get_inference_transform(image_size=image_size)

	def _bytes_to_image(self, image_bytes: bytes) -> Image.Image:
		return Image.open(io.BytesIO(image_bytes)).convert("RGB")

	@torch.inference_mode()
	def predict(self, image: Image.Image | bytes, top_k: int = 5) -> List[Dict[str, Any]]:
		"""
		输入 PIL.Image 或原始字节，返回 top_k 预测列表。
		"""
		if isinstance(image, (bytes, bytearray)):
			img = self._bytes_to_image(bytes(image))
		else:
			img = image

		tensor = self.transform(img).unsqueeze(0).to(self.device)
		logits = self.model(tensor)
		probs = F.softmax(logits, dim=1)
		top_k = max(1, min(top_k, self.num_classes))
		values, indices = torch.topk(probs, k=top_k, dim=1)
		values = values[0].tolist()
		indices = indices[0].tolist()

		results: List[Dict[str, Any]] = []
		for score, idx in zip(values, indices):
			label = self.labels[idx] if 0 <= idx < len(self.labels) else str(idx)
			results.append({"label": label, "probability": float(score), "index": int(idx)})
		return results


