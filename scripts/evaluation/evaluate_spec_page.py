#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
页级小样本验收：行数/行文本/字符数/点数/缩进/行距/重叠。

不做识别器评估；只验证生成结果与源 WPTT 的结构一致性和可读性代理指标。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.datasets.load_wptt import load_wptt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--page_dir', required=True)
    ap.add_argument('--source_wptt', default=None)
    args = ap.parse_args()

    d = Path(args.page_dir)
    meta = json.loads((d / 'page.json').read_text(encoding='utf-8'))
    traj = np.load(d / 'page.npy')
    lines = meta.get('lines', [])

    result = {
        'author_id': meta.get('author_id'),
        'source_page': meta.get('source_page'),
        'generated_lines': len(lines),
        'generated_chars': sum(len(x.get('char_points', [])) for x in lines),
        'generated_points': int(len(traj)),
        'finite_points': bool(np.isfinite(traj).all()),
        'states_valid': bool(np.isin(np.sign(traj[:, 2]), [-1, 1]).all()),
        'line_point_ranges_valid': all(
            x['point_start'] < x['point_end'] <= len(traj) for x in lines
        ),
        'line_indents': [float(x.get('indent', 0)) for x in lines],
        'line_y_offsets': [float(x.get('y_offset', 0)) for x in lines],
        'line_y_steps': [float(x.get('y_step', 0)) for x in lines],
    }

    if args.source_wptt:
        src = load_wptt(args.source_wptt)
        src_texts = [l.get('text', '') for l in src.get('lines', []) if l.get('text', '')]
        gen_texts = [x.get('text', '') for x in lines]
        result['source_lines'] = len(src_texts)
        result['line_count_match'] = len(src_texts) == len(gen_texts)
        result['text_exact_lines'] = sum(a == b for a, b in zip(src_texts, gen_texts))
        result['text_coverage'] = (result['text_exact_lines'] / len(src_texts)
                                   if src_texts else 0.0)
        result['source_chars'] = sum(len(t) for t in src_texts)
        result['generated_chars'] = sum(len(t) for t in gen_texts)

    spans = []
    for x in lines:
        a, b = int(x['point_start']), int(x['point_end'])
        if 0 <= a < b <= len(traj):
            spans.append((a, b))
    spans.sort()
    overlaps = sum(max(0, spans[i][1] - spans[i + 1][0])
                   for i in range(len(spans) - 1))
    result['point_overlap'] = int(overlaps)
    result['valid_geometry'] = bool(
        result['finite_points'] and result['states_valid']
        and result['line_point_ranges_valid'] and result['point_overlap'] == 0
    )

    out = d / 'eval.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
