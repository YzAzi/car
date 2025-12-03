from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import csv

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from tqdm import tqdm

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from app.backend.models.model import create_mobilenet_v3
from app.backend.utils.transforms import get_train_transform, get_inference_transform


class ClassIndexRemapper:
	def __init__(self, mapping: Dict[int, int]):
		self.mapping = mapping

	def __call__(self, index: int) -> int:
		if index not in self.mapping:
			raise KeyError(f"验证集类别索引 {index} 未在训练集映射中找到")
		return self.mapping[index]


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train MobileNetV3 for car model classification (ImageFolder).")
	# 支持单目录随机划分 或 显式的 train/val 目录
	parser.add_argument("--data_dir", type=str, default="", help="Root of dataset in ImageFolder format (train/val will be split).")
	parser.add_argument("--train_dir", type=str, default="", help="Path to training dataset (ImageFolder).")
	parser.add_argument("--val_dir", type=str, default="", help="Path to validation dataset (ImageFolder).")
	parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save weights and labels.")
	parser.add_argument("--epochs", type=int, default=15)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--weight_decay", type=float, default=1e-4)
	parser.add_argument("--num_workers", type=int, default=2)
	parser.add_argument("--val_ratio", type=float, default=0.2)
	parser.add_argument("--image_size", type=int, default=224)
	parser.add_argument("--variant", type=str, default="large", choices=["large", "small"])
	parser.add_argument("--device", type=str, default="", help='Set "cuda" or "cpu"; empty for auto')
	parser.add_argument("--labels_csv", type=str, default="", help="Optional CSV (e.g., companies.csv) to define label names.")
	parser.add_argument("--labels_csv_name_column", type=str, default="name", help="Name column in labels CSV.")
	parser.add_argument("--labels_csv_lowercase", action="store_true", help="Lowercase names from CSV before matching.")
	return parser.parse_args()


def build_dataloaders(
	data_dir: Optional[Path],
	train_dir: Optional[Path],
	val_dir: Optional[Path],
	image_size: int,
	batch_size: int,
	num_workers: int,
	val_ratio: float,
) -> Tuple[DataLoader, DataLoader, Dict[int, str]]:
	transform_train = get_train_transform(image_size)
	transform_val = get_inference_transform(image_size)

	if train_dir and val_dir:
		train_dataset = datasets.ImageFolder(root=str(train_dir), transform=transform_train)
		val_dataset_raw = datasets.ImageFolder(root=str(val_dir), transform=transform_val)
		# 校验类别集合并对齐 val 的索引到 train 的映射
		train_c2i = train_dataset.class_to_idx
		val_c2i = val_dataset_raw.class_to_idx
		if set(train_c2i.keys()) != set(val_c2i.keys()):
			raise ValueError(f"train 与 val 的类别集合不一致。\ntrain: {sorted(train_c2i.keys())}\nval: {sorted(val_c2i.keys())}")
		if list(train_c2i.keys()) != list(val_c2i.keys()):
			print("[WARN] train 与 val 类别顺序不同，将在验证集上重映射为与 train 相同的索引。")
		remap = {val_c2i[name]: train_c2i[name] for name in val_c2i.keys()}
		val_dataset = datasets.ImageFolder(
			root=str(val_dir),
			transform=transform_val,
			target_transform=ClassIndexRemapper(remap),
		)
		idx_to_class = {v: k for k, v in train_c2i.items()}
		train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
		val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
		return train_loader, val_loader, idx_to_class

	# 回退到单目录随机划分
	if not data_dir:
		raise ValueError("请提供 --train_dir 与 --val_dir，或提供单一 --data_dir。")
	full_dataset = datasets.ImageFolder(root=str(data_dir), transform=transform_train)
	total_len = len(full_dataset)
	val_len = max(1, int(total_len * val_ratio))
	train_len = total_len - val_len
	train_subset, val_subset = random_split(full_dataset, lengths=[train_len, val_len])
	# 验证子集使用推理预处理
	val_subset.dataset.transform = transform_val

	train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
	val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
	idx_to_class = {v: k for k, v in full_dataset.class_to_idx.items()}
	return train_loader, val_loader, idx_to_class


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Tuple[float, float]:
	model.eval()
	total_loss = 0.0
	total_correct = 0
	total_samples = 0
	with torch.inference_mode():
		for images, targets in loader:
			images = images.to(device, non_blocking=True)
			targets = targets.to(device, non_blocking=True)
			logits = model(images)
			loss = criterion(logits, targets)
			total_loss += float(loss.item()) * images.size(0)
			preds = logits.argmax(dim=1)
			total_correct += int((preds == targets).sum().item())
			total_samples += images.size(0)
	avg_loss = total_loss / max(1, total_samples)
	avg_acc = total_correct / max(1, total_samples)
	return avg_loss, avg_acc


def train() -> None:
	args = parse_args()
	device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

	data_dir = Path(args.data_dir) if args.data_dir else None
	train_dir = Path(args.train_dir) if args.train_dir else None
	val_dir = Path(args.val_dir) if args.val_dir else None
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	train_loader, val_loader, idx_to_class = build_dataloaders(
		data_dir=data_dir,
		train_dir=train_dir,
		val_dir=val_dir,
		image_size=args.image_size,
		batch_size=args.batch_size,
		num_workers=args.num_workers,
		val_ratio=args.val_ratio,
	)

	num_classes = len(idx_to_class)
	model = create_mobilenet_v3(num_classes=num_classes, variant=args.variant, pretrained=True).to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
	scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

	best_val_acc = 0.0
	best_path = output_dir / "best_mobilenetv3.pth"
	labels_path = output_dir / "labels.json"

	# 生成/对齐标签映射（索引->类别名）
	def normalize(s: str) -> str:
		# 更鲁棒：统一大小写、下划线/连字符作为空格、去除非字母数字并压缩空白
		t = s.strip()
		if args.labels_csv_lowercase:
			t = t.lower()
		t = t.replace("_", " ").replace("-", " ")
		import re as _re
		t = _re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
		t = _re.sub(r"\s+", " ", t)
		return t

	labels: List[str]
	if args.labels_csv:
		csv_path = Path(args.labels_csv)
		with csv_path.open("r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			if args.labels_csv_name_column not in reader.fieldnames:
				raise ValueError(f"CSV缺少列: {args.labels_csv_name_column}")
			orig_and_norm = [
				(row[args.labels_csv_name_column].strip(), normalize(row[args.labels_csv_name_column]))
				for row in reader
				if row.get(args.labels_csv_name_column)
			]
		# 将数据集中类名按 idx 顺序映射到 CSV 中的名称（鲁棒归一化匹配，保留CSV原始展示名）
		idx_ordered_class_names = [idx_to_class[i] for i in range(num_classes)]
		norm_to_orig = {}
		for orig, norm in orig_and_norm:
			if norm and norm not in norm_to_orig:
				norm_to_orig[norm] = orig
		mapped: List[str] = []
		warnings: List[str] = []
		for cname in idx_ordered_class_names:
			key = normalize(cname)
			if key in norm_to_orig:
				mapped.append(norm_to_orig[key])
			else:
				mapped.append(cname)  # 回退为数据集名称
				warnings.append(cname)
		if warnings:
			print(f"[WARN] 以下数据集类别未在CSV中找到匹配，将使用原名：{warnings}")
		labels = mapped
	else:
		labels = [idx_to_class[i] for i in range(num_classes)]

	# 保存标签
	with open(labels_path, "w", encoding="utf-8") as f:
		json.dump({"labels": labels}, f, ensure_ascii=False, indent=2)

	for epoch in range(1, args.epochs + 1):
		model.train()
		progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
		for images, targets in progress:
			images = images.to(device, non_blocking=True)
			targets = targets.to(device, non_blocking=True)

			optimizer.zero_grad(set_to_none=True)
			logits = model(images)
			loss = criterion(logits, targets)
			loss.backward()
			optimizer.step()

			progress.set_postfix(loss=float(loss.item()))

		val_loss, val_acc = evaluate(model, val_loader, device, criterion)
		scheduler.step()
		print(f"[VAL] loss={val_loss:.4f} acc={val_acc:.4f}")

		# 保存最佳
		if val_acc >= best_val_acc:
			best_val_acc = val_acc
			state = {
				"state_dict": model.state_dict(),
				"epoch": epoch,
				"val_acc": best_val_acc,
				"num_classes": num_classes,
				"variant": args.variant,
				"image_size": args.image_size,
			}
			torch.save(state, best_path)
			print(f"Saved best to: {best_path} (acc={best_val_acc:.4f})")

	print("Training finished.")


if __name__ == "__main__":
	train()


