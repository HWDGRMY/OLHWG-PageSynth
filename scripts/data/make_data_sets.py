#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从官方 datas.npy + 全量 .pot 重建结果生成三种数据选择。

set1: 全部官方
set2: 官方 >=1000 字用官方，否则用重建
set3: 官方 <1000 或 重建字数 > 官方字数 时用重建，否则用官方
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--official', default='data/processed/datas.npy')
    ap.add_argument('--rebuilt',
                    default='data/processed/datas_rebuilt_all.npy')
    ap.add_argument('--out_dir', default='data/processed')
    ap.add_argument('--sets', nargs='+', choices=['set1', 'set2', 'set3'],
                    default=['set1', 'set2', 'set3'],
                    help='只生成指定数据组合')
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    official = np.load(args.official, allow_pickle=True)
    rebuilt = np.load(args.rebuilt, allow_pickle=True).item()
    keys = sorted(int(k) for k in rebuilt.keys())

    set1, set2, set3 = {}, {}, {}
    rows = []
    for k in keys:
        off = official[k] if k < len(official) and official[k] is not None else []
        reb = rebuilt[k]
        off_n, reb_n = len(off), len(reb)
        incomplete = off_n < 1000
        use3 = 'rebuilt' if (incomplete or reb_n > off_n) else 'official'
        use2 = 'rebuilt' if incomplete else 'official'
        set1[k] = off
        set2[k] = reb if use2 == 'rebuilt' else off
        set3[k] = reb if use3 == 'rebuilt' else off
        rows.append((k, off_n, reb_n, 'incomplete' if incomplete else 'complete',
                     use2, use3, reb_n - off_n))

    names = {
        'set1': ('datas_set1_official.npy', set1),
        'set2': ('datas_set2_official_300rebuilt.npy', set2),
        'set3': ('datas_set3_official_814rebuilt.npy', set3),
    }
    for key in args.sets:
        name, data = names[key]
        np.save(out / name, np.array(data, dtype=object), allow_pickle=True)
        print(name, len(data))

    with (out / 'writer_sources_3sets.csv').open('w', encoding='utf-8-sig') as f:
        f.write('cont_idx,official_chars,rebuilt_chars,status,set2_source,set3_source,difference\n')
        for row in rows:
            f.write(','.join(str(x) for x in row) + '\n')

    print(json.dumps({
        'set1': len(set1), 'set2': len(set2), 'set3': len(set3),
        'set1_official': sum(1 for k in keys if set1[k] is not None),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
