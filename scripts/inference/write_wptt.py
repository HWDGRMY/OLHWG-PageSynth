#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把生成页写成 CASIA 风格 .wptt。

输入 page_bundle.json / page.npy / page.json。
输出 .wptt 可由 src.datasets.load_wptt.load_wptt 读回。
注意：发布版 WPTT 格式本身没有字符级 stroke_indices，本写出器只写行级
stroke_indices 和字符标签；字符框/字符笔画信息保留在 page_bundle.json。
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def _tag_bytes(ch):
    b = ch.encode('gbk')
    if len(b) == 2:
        return b
    if len(b) == 1:
        return bytes([0, b[0]])
    return b'\x00?'


def _strokes_from_page(traj):
    strokes, cur = [], []
    for p in traj:
        cur.append([float(p[0]), float(p[1])])
        if p[2] < 0:
            if cur:
                strokes.append(cur)
            cur = []
    if cur:
        strokes.append(cur)
    return strokes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--page_dir', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--page_index', type=int, default=0)
    args = ap.parse_args()

    d = Path(args.page_dir)
    traj = np.load(d / 'page.npy')
    meta = json.loads((d / 'page.json').read_text(encoding='utf-8'))
    bundle_path = d / 'page_bundle.json'
    if bundle_path.exists():
        bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
        strokes = bundle['strokes']
        lines = bundle['lines']
    else:
        strokes = _strokes_from_page(traj)
        lines = []

    # 坐标量化到 0.1 单位，平移避免负坐标
    pts = np.array([p for s in strokes for p in s], dtype=np.float64)
    if len(pts) == 0:
        raise ValueError('no strokes')
    xmin, ymin = pts[:, 0].min(), pts[:, 1].min()
    q = np.round((pts - [xmin, ymin] + 1.0) * 10.0).astype(np.int64)
    if q.max() > 65535:
        raise ValueError('coordinates exceed uint16')
    qi = 0

    out = Path(args.out) if args.out else d / 'generated.wptt'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        # 与 load_wptt 的读取顺序一致
        f.write(struct.pack('<I', 54))
        f.write(b'OLHWDB  ')
        # illustration_len = 54 - 54 = 0
        f.write(b'GBK'.ljust(20, b' '))
        f.write(struct.pack('<H', 2))
        f.write(b'ONLINE'.ljust(20, b' '))
        f.write(struct.pack('<I', 0))
        f.write(struct.pack('<I', int(args.page_index)))
        f.write(struct.pack('<I', len(strokes)))
        for s in strokes:
            f.write(struct.pack('<H', len(s)))
            for _ in s:
                f.write(struct.pack('<HH', int(q[qi, 0]), int(q[qi, 1])))
                qi += 1
        f.write(struct.pack('<H', len(lines)))
        for line in lines:
            idx = line.get('stroke_indices', [])
            f.write(struct.pack('<H', len(idx)))
            for i in idx:
                f.write(struct.pack('<H', int(i)))
            text = line.get('text', '')
            f.write(struct.pack('<H', len(text)))
            for ch in text:
                f.write(_tag_bytes(ch))

    # 读回验证
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.datasets.load_wptt import load_wptt
    back = load_wptt(str(out))
    print(json.dumps({
        'out': str(out),
        'bytes': out.stat().st_size,
        'strokes': len(back['strokes']),
        'lines': len(back['lines']),
        'texts': [l['text'] for l in back['lines'][:3]],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
