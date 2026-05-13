"""
生成训练用的标准化标签文件。
输出 CSV: image_path, gender (0=female, 1=male)

用法:
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/prepare_labels.py
"""

import csv
import numpy as np
from pathlib import Path
from scipy.io import loadmat

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PETA_DIR = DATA_DIR / "PETA" / "PETA dataset"
MARKET_DIR = DATA_DIR / "Market-1501" / "Market-1501-v15.09.15"


def prepare_peta():
    """解析 PETA 标签，将身份级别标签映射到所有图像"""
    subsets = ["3DPeS", "CAVIAR4REID", "CUHK", "GRID", "MIT", "PRID",
               "SARC3D", "TownCentre", "VIPeR", "i-LID"]

    records = []

    for subset in subsets:
        archive_dir = PETA_DIR / subset / "archive"
        label_path = archive_dir / "Label.txt"

        if not label_path.exists() or not archive_dir.exists():
            continue

        pid_to_gender = {}
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                raw_id = parts[0]
                attrs = set(parts[1:])

                if "personalMale" in attrs:
                    gender = 1
                elif "personalFemale" in attrs:
                    gender = 0
                else:
                    continue

                clean_id = raw_id.replace(".png", "").replace(".jpg", "").replace(".bmp", "").replace(".jpeg", "")
                pid_to_gender[clean_id] = gender

        img_files = sorted(
            list(archive_dir.glob("*.jpg")) +
            list(archive_dir.glob("*.png")) +
            list(archive_dir.glob("*.bmp")) +
            list(archive_dir.glob("*.jpeg"))
        )

        for img_path in img_files:
            if img_path.name == "Label.txt":
                continue

            stem = img_path.stem
            matched_gender = None

            if stem in pid_to_gender:
                matched_gender = pid_to_gender[stem]
            else:
                pid = stem.split("_")[0]
                if pid in pid_to_gender:
                    matched_gender = pid_to_gender[pid]

            if matched_gender is not None:
                rel_path = img_path.relative_to(DATA_DIR)
                records.append((str(rel_path), matched_gender))

    out_path = DATA_DIR / "peta_gender_labels.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gender"])
        writer.writerows(records)

    male = sum(1 for _, g in records if g == 1)
    female = sum(1 for _, g in records if g == 0)
    print(f"PETA: {len(records)} 张图像已标注")
    print(f"  男性: {male}, 女性: {female}")
    print(f"  保存: {out_path}")
    return records


def prepare_market1501():
    """将 Market-1501 身份级别属性映射到图像级别"""
    mat = loadmat(str(DATA_DIR / "Market-1501" / "market_attribute.mat"), squeeze_me=True)
    market_attr = mat["market_attribute"]

    pid_to_gender = {}

    for subset_name in ["train", "test"]:
        subset = market_attr[subset_name].item()
        ids = subset["image_index"].item().flatten()
        genders = subset["gender"].item().flatten()

        for pid, g in zip(ids, genders):
            pid_str = str(pid).zfill(4)
            if g == 1:
                pid_to_gender[pid_str] = 1
            elif g == 2:
                pid_to_gender[pid_str] = 0

    records = []
    for split_dir in ["bounding_box_train", "bounding_box_test", "query"]:
        img_dir = MARKET_DIR / split_dir
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.glob("*.jpg")):
            pid = img_path.name.split("_")[0]
            if pid in pid_to_gender:
                rel_path = img_path.relative_to(DATA_DIR)
                records.append((str(rel_path), pid_to_gender[pid], split_dir))

    out_path = DATA_DIR / "market1501_gender_labels.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gender", "split"])
        writer.writerows(records)

    male = sum(1 for _, g, _ in records if g == 1)
    female = sum(1 for _, g, _ in records if g == 0)
    print(f"\nMarket-1501: {len(records)} 张图像已标注")
    print(f"  男性: {male}, 女性: {female}")

    for split in ["bounding_box_train", "bounding_box_test", "query"]:
        n = sum(1 for _, _, s in records if s == split)
        print(f"  {split}: {n}")

    print(f"  保存: {out_path}")
    return records


if __name__ == "__main__":
    print("=" * 50)
    print("生成标准化性别标签文件")
    print("=" * 50)
    peta = prepare_peta()
    market = prepare_market1501()
    print(f"\n总可用训练数据: {len(peta) + len(market)} 张图像")
