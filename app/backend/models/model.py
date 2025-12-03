from typing import Literal

import torch
import torch.nn as nn
from torchvision import models


Variant = Literal["large", "small"]


def create_mobilenet_v3(num_classes: int, variant: Variant = "large", pretrained: bool = True) -> nn.Module:
	"""
	创建并返回一个根据类别数定制的 MobileNetV3 模型。
	"""
	if variant not in ("large", "small"):
		raise ValueError(f"Unsupported MobileNetV3 variant: {variant}")

	if variant == "large":
		# torchvision >=0.13 使用 weights 参数；为了兼容，使用 try/except
		try:
			model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
		except Exception:
			model = models.mobilenet_v3_large(pretrained=pretrained)
	else:
		try:
			model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
		except Exception:
			model = models.mobilenet_v3_small(pretrained=pretrained)

	# 替换分类头
	# MobileNetV3 的 classifier 通常是一个 Sequential，最后一层是 Linear
	if isinstance(model.classifier, nn.Sequential):
		# 尝试获取最后一层的 in_features
		last_linear_idx = None
		for idx in reversed(range(len(model.classifier))):
			if isinstance(model.classifier[idx], nn.Linear):
				last_linear_idx = idx
				break
		if last_linear_idx is None:
			raise RuntimeError("Cannot find Linear layer in MobileNetV3 classifier")

		in_features = model.classifier[last_linear_idx].in_features
		new_linear = nn.Linear(in_features, num_classes)
		# 保持原结构，将最后一层替换为新层
		classifier_layers = list(model.classifier)
		classifier_layers[last_linear_idx] = new_linear
		model.classifier = nn.Sequential(*classifier_layers)
	else:
		# 极少数版本中 classifier 不是 Sequential，做兜底处理
		if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
			in_features = model.classifier.in_features
			model.classifier = nn.Linear(in_features, num_classes)
		else:
			raise RuntimeError("Unexpected MobileNetV3 classifier structure")

	return model


