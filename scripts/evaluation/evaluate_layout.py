#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file: evaluate_layout.py
@description: 按论文 Table 3 的 ∇1–∇8 评估本地行布局（不含 AR/CR）。

说明：
- 官方文本行识别器未发布，AR/CR 无法计算；
- all_datas.npy 没有官方 1000/200 行级划分，默认取最后 200 位作者做代理测试集；
- 同时报告无 prefix（Unconditional 风格）和 10 字真实 prefix（In-Context）。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.box_lstm import BoxLstm
from src.pipeline.box_layout import boxes_from_lstm
from src.evaluation.layout_metrics import binary_geometric_features


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--n_writers', type=int, default=200,
                   help='代理测试作者数，默认最后 200 位')
    p.add_argument('--lines_per_writer', type=int, default=3)
    p.add_argument('--prefix_len', type=int, default=10)
    p.add_argument('--output', default='outputs/eval_layout.json')
    p.add_argument('--device', default=None)
    return p.parse_args()


def real_boxes(tag, duration, traj):
    """从真实行轨迹拆出 [h,w,center,delta]。"""
    dur = np.array([0] + list(duration))
    idx = np.cumsum(dur)
    line = np.asarray(traj, dtype=np.float32).copy()
    line[:, :2] = np.cumsum(line[:, :2], axis=0)
    out = []
    x_left = 0.0
    for k in range(len(tag)):
        # 空标签不产生字符框；调用方也必须用同样过滤后的 text
        if not tag[k]:
            continue
        part = line[idx[k]:idx[k + 1]]
        if len(part) == 0:
            continue
        h = float(part[:, 1].max() - part[:, 1].min())
        w = float(part[:, 0].max() - part[:, 0].min())
        c = float((part[:, 1].max() + part[:, 1].min()) / 2.0)
        xmin = float(part[:, 0].min())
        xmax = float(part[:, 0].max())
        out.append([h, w, c, xmin - x_left])
        x_left = xmax
    return np.asarray(out, dtype=np.float32)


def diff_features(real, pred, start=0):
    fr = binary_geometric_features(real.tolist())
    fp = binary_geometric_features(pred.tolist())
    k = min(len(fr), len(fp))
    if k <= start:
        return np.zeros(0, dtype=np.float32)
    return np.abs(fr[start:k] - fp[start:k]).mean(axis=0)


def main():
    args = parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    datas = np.load(ROOT / cfg['data']['all_datas_npy'], allow_pickle=True)
    dictionary = np.load(ROOT / cfg['data']['dictionary_npy'], allow_pickle=True).tolist()
    char_boxes = np.load(ROOT / cfg['data']['char_boxes_npy'], allow_pickle=True)

    model = BoxLstm(device)
    model.load_state_dict(torch.load(ROOT / cfg['models']['box_lstm_ckpt'], map_location='cpu'))
    model.to(device).eval()

    start = max(0, len(datas) - args.n_writers)
    unc, cond = [], []
    n_lines = 0
    for wi in range(start, len(datas)):
        data = datas[wi]
        n = int(data.get('line_num', 0))
        for li in range(min(args.lines_per_writer, n)):
            tag = data.get(f'{li}tag')
            dur = data.get(f'{li}duration')
            traj = data.get(f'{li}')
            if tag is None or dur is None or traj is None:
                continue
            m = min(len(tag), 25)
            tag, dur = tag[:m], dur[:m]
            if len(tag) <= args.prefix_len + 2:
                continue
            rb = real_boxes(tag, dur, traj)
            text = ''.join(c for c in tag if c)
            # 真实框和文本必须逐字对齐；空标签行在过滤后可能长度不一致
            if len(rb) != len(text) or len(rb) <= args.prefix_len + 2:
                continue
            pu = boxes_from_lstm(model, text, dictionary, char_boxes, device)
            pc = boxes_from_lstm(model, text, dictionary, char_boxes, device,
                                 prefix_boxes=rb[:args.prefix_len],
                                 prefix_text=text[:args.prefix_len])
            # 无 prefix：全行；条件：前 10 框为真值，只评估后段
            du = diff_features(rb, pu)
            dc = diff_features(rb, pc, start=args.prefix_len - 1)
            # 必须成对比较：同一个行既有无 prefix，也有 prefix；
            # 否则两组样本集不同，均值会被短行/异常行带偏。
            if len(du) == 8 and len(dc) == 8:
                unc.append(du)
                cond.append(dc)
                n_lines += 1
            if n_lines % 100 == 0:
                print(f'{n_lines} lines ...')

    unc = np.asarray(unc)
    cond = np.asarray(cond)
    result = {
        'n_lines': n_lines,
        'test_writers': [start, len(datas) - 1],
        'prefix_len': args.prefix_len,
        'unconditional': {
            'mean': unc.mean(axis=0).tolist() if len(unc) else None,
            'std': unc.std(axis=0).tolist() if len(unc) else None,
            'median': np.median(unc, axis=0).tolist() if len(unc) else None,
        },
        'conditional_prefix': {
            'mean': cond.mean(axis=0).tolist() if len(cond) else None,
            'std': cond.std(axis=0).tolist() if len(cond) else None,
            'median': np.median(cond, axis=0).tolist() if len(cond) else None,
        },
        'paper_table3': {
            'unconditional': [0.048, 0.132, 0.034, 0.063, 0.160, 0.139, 0.366, 0.408],
            'in_context': [0.046, 0.122, 0.062, 0.058, 0.129, 0.129, 0.364, 0.419],
        },
        'notes': 'Proxy split: last N writers; official line-level split and recognizer are unavailable.',
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
