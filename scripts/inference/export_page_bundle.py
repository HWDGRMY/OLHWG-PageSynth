#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把页级生成结果导出为无歧义中间格式。

输入：page.npy（绝对坐标 + state）、page.json（行/字符点区间）。
输出：page_bundle.json，含 strokes、每行 stroke_indices、每字符 stroke_indices；
后续可按 CASIA .wptt 的行记录格式转换。
"""

import argparse
import json
from pathlib import Path

import numpy as np


def split_strokes(traj):
    strokes = []
    cur = []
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
    args = ap.parse_args()
    d = Path(args.page_dir)
    traj = np.load(d / 'page.npy')
    meta = json.loads((d / 'page.json').read_text(encoding='utf-8'))
    if traj.ndim != 2 or traj.shape[1] != 3:
        raise ValueError('page.npy must be (N,3)')

    strokes = split_strokes(traj)
    stroke_points = []
    for s in strokes:
        stroke_points.extend(s)
    if len(stroke_points) != len(traj):
        raise ValueError('stroke split does not cover all points')

    # 每个 stroke 在 page.npy 中的点区间
    ranges = []
    k = 0
    for s in strokes:
        ranges.append((k, k + len(s)))
        k += len(s)

    lines = []
    for line in meta.get('lines', []):
        ls, le = int(line['point_start']), int(line['point_end'])
        line_strokes = [i for i, (a, b) in enumerate(ranges) if a >= ls and b <= le]
        chars = []
        for cp in line.get('char_points', []):
            cs, ce = int(cp['point_start']), int(cp['point_end'])
            char_strokes = [i for i, (a, b) in enumerate(ranges) if a >= cs and b <= ce]
            chars.append({
                'tag': cp['char'],
                'point_start': cs,
                'point_end': ce,
                'stroke_indices': char_strokes,
                'box': cp.get('box'),
            })
        lines.append({
            'text': line['text'],
            'point_start': ls,
            'point_end': le,
            'indent': line.get('indent'),
            'y_offset': line.get('y_offset'),
            'y_step': line.get('y_step'),
            'stroke_indices': line_strokes,
            'characters': chars,
        })

    bundle = {
        'format': 'OLHWG-generated-page-v1',
        'author_id': meta.get('author_id'),
        'orig_id': meta.get('orig_id'),
        'source_page': meta.get('source_page'),
        'num_strokes': len(strokes),
        'strokes': strokes,
        'lines': lines,
    }
    out = d / 'page_bundle.json'
    out.write_text(json.dumps(bundle, ensure_ascii=False), encoding='utf-8')
    print(out, 'strokes', len(strokes), 'lines', len(lines))


if __name__ == '__main__':
    main()
