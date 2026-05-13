"""
运行所有对比实验。
用法: KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/run_all_experiments.py
"""

import subprocess
import sys
import time

EXPERIMENTS = [
    {"dataset": "market1501", "arch": "resnet50", "epochs": "15"},
    {"dataset": "market1501", "arch": "resnet18", "epochs": "15"},
    {"dataset": "peta", "arch": "resnet50", "epochs": "15"},
    {"dataset": "peta", "arch": "resnet18", "epochs": "15"},
]


def main():
    for i, exp in enumerate(EXPERIMENTS, 1):
        name = f"{exp['dataset']}_{exp['arch']}"
        print(f"\n{'='*60}")
        print(f"实验 {i}/{len(EXPERIMENTS)}: {name}")
        print(f"{'='*60}")

        t0 = time.time()
        cmd = [
            sys.executable, "train.py",
            "--dataset", exp["dataset"],
            "--arch", exp["arch"],
            "--epochs", exp["epochs"],
            "--batch-size", "32",
            "--lr", "0.001",
            "--num-workers", "0",
        ]
        result = subprocess.run(cmd, cwd="scripts")

        elapsed = time.time() - t0
        status = "成功" if result.returncode == 0 else f"失败 (code={result.returncode})"
        print(f"\n实验 {name} {status}，耗时 {elapsed/60:.1f} 分钟")

    print(f"\n{'='*60}")
    print("所有实验完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
