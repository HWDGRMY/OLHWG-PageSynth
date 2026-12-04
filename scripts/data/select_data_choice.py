#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""切换 datas_full.npy 的数据选择。

用法：
    python scripts/data/select_data_choice.py --choice set2
    python scripts/data/select_data_choice.py --choice set1 --dry-run

切换后默认不自动重算 style_features；加 --rebuild-style 才会删除并重算。
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DP = ROOT / 'data' / 'processed'
CHOICES = {
    'set1': DP / 'datas_set1_official.npy',
    'set2': DP / 'datas_set2_official_300rebuilt.npy',
    'set3': DP / 'datas_set3_official_814rebuilt.npy',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--choice', required=True, choices=sorted(CHOICES))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--rebuild-style', action='store_true')
    args = ap.parse_args()

    src = CHOICES[args.choice]
    dst = DP / 'datas_full.npy'
    if not src.exists():
        raise FileNotFoundError(src)
    arr = np.load(src, allow_pickle=True)
    try:
        data = arr.item()
    except ValueError:
        data = arr
    n = len(data)
    print(f'choice={args.choice} path={src} size={src.stat().st_size} authors={n}')
    if args.dry_run:
        return
    backup = DP / 'backups' / 'datas_full.before_switch.npy'
    backup.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.copy2(dst, backup)
        print('backup ->', backup)
    shutil.copy2(src, dst)
    print('datas_full.npy ->', src)
    if args.rebuild_style:
        sf = DP / 'style_features'
        if sf.exists():
            shutil.rmtree(sf)
        print('removed style_features; run prepare_data.py next')


if __name__ == '__main__':
    main()
