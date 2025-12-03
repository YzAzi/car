from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


def normalize_name(name: str, lower: bool, strip: bool) -> str:
	s = name.strip() if strip else name
	return s.lower() if lower else s


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Generate labels.json from a CSV file (e.g., companies.csv).")
	parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file.")
	parser.add_argument("--name_column", type=str, default="name", help="Column name that holds class names.")
	parser.add_argument("--rank_column", type=str, default="rank", help="Optional column to sort by (asc).")
	parser.add_argument("--output", type=str, default="checkpoints/labels.json", help="Output labels.json path.")
	parser.add_argument("--lowercase", action="store_true", help="Lowercase names in output.")
	parser.add_argument("--no-strip", action="store_true", help="Do not strip whitespace from names.")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	csv_path = Path(args.csv_path)
	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	with csv_path.open("r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		rows = list(reader)
		if args.rank_column in reader.fieldnames:
			def try_int(x: str) -> int:
				try:
					return int(x)
				except Exception:
					return 10**9
			rows.sort(key=lambda r: try_int(r.get(args.rank_column, "")))

	labels: List[str] = []
	for r in rows:
		if args.name_column not in r:
			raise ValueError(f"CSV missing column: {args.name_column}")
		raw = r[args.name_column]
		name = normalize_name(raw, lower=args.lowercase, strip=not args.no_strip)
		if name:
			labels.append(name)

	with out_path.open("w", encoding="utf-8") as f:
		json.dump({"labels": labels}, f, ensure_ascii=False, indent=2)
	print(f"Saved {len(labels)} labels to {out_path}")


if __name__ == "__main__":
	main()


