"""Run all 8 stages sequentially. For partial / individual runs invoke the
matching s*_*.py file directly. All intermediate state is cached under
outputs/cache/, so re-running run_all.py after a successful s2_train.py will
*skip* re-training (each model is loaded from disk).
"""
from __future__ import annotations

import importlib
import time

STAGES = [
    "s1_data_eda",
    "s2_train",
    "s3_evaluate",
    "s4_calibration",
    "s5_threshold",
    "s6_shap",
    "s7_fairness",
    "s8_summary",
]


def main() -> None:
    t_start = time.time()
    for stage in STAGES:
        t0 = time.time()
        print(f"\n{'#' * 80}\n#  {stage}\n{'#' * 80}\n")
        importlib.import_module(stage).main()
        print(f"\n[{stage}] completed in {time.time() - t0:.1f}s\n")
    print(f"\nALL STAGES ✓  ({time.time() - t_start:.1f}s total)")


if __name__ == "__main__":
    main()
