from typing import Tuple

from torchvision import transforms


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
	"""
	推理阶段的图像预处理。
	"""
	return transforms.Compose(
		[
			transforms.Resize(int(image_size * 1.15)),
			transforms.CenterCrop(image_size),
			transforms.ToTensor(),
			transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
		]
	)


def get_train_transform(image_size: int = 224) -> transforms.Compose:
	"""
	训练阶段的数据增强与预处理。
	"""
	return transforms.Compose(
		[
			transforms.RandomResizedCrop(image_size),
			transforms.RandomHorizontalFlip(),
			transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
			transforms.ToTensor(),
			transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
		]
	)


