#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
官方行级生成入口。

对应 generate_line.py：
- 目标行：all_datas.npy 的 writer_index / line；
- 文本、真实框：该行 tag/duration/traj；
- 行风格：get_style_ref(line_datas, writer_index)，真实行走廊前 1000 步；
- 前缀：0 / 10 / all，前 P 个真实框作为 In-Context。
输出 line.npy + line.png + meta.json。
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.unet_ddpm import DDPM
from src.models.style_encoder import StyleEncoder
from src.models.box_lstm import BoxLstm
from src.pipeline.box_layout import boxes_from_lstm, hwcd_to_bboxes
from src.pipeline.line_assembler import put_char
from src.utils.draw_utils import draw_line

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EOS, SOS, END = 4052, 4053, 4054


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--writer_index', type=int, required=True)
    p.add_argument('--line', type=int, required=True)
    p.add_argument('--prefix_len', default='0', help='0 / 整数 / all')
    p.add_argument('--output_dir', default='outputs/line_official')
    p.add_argument('--seed', type=int, default=None)
    return p.parse_args()


def _style_ref(data):
    """官方 get_style_ref：随机取一行，前 1000 步。"""
    n = int(data.get('line_num', 0))
    if n <= 0:
        return None
    for _ in range(20):
        k = np.random.randint(0, n)
        traj = data.get(f'{k}')
        if traj is not None and len(traj) > 0:
            arr = np.zeros((1000, 3), dtype=np.float32)
            take = min(1000, len(traj))
            arr[:take] = np.asarray(traj[:take], dtype=np.float32)
            arr[take:, 2] = -1.0
            return arr[None, ...]
    return None


def _labels(tag, duration, mydict):
    labels, durs, chars = [], [], []
    for ch, d in zip(tag, duration):
        if not ch or ch not in mydict:
            continue
        cid = mydict.index(ch)
        n = max(8, int(d))
        labels.append([SOS] + [cid] * (n - 2) + [END])
        durs.append(n)
        chars.append(ch)
    return labels, durs, chars


def _target_boxes(tag, duration, traj):
    idx = np.cumsum([0] + list(duration))
    line = np.asarray(traj, dtype=np.float32).copy()
    line[:, :2] = np.cumsum(line[:, :2], axis=0)
    boxes, chars = [], []
    x_left = 0.0
    for k, ch in enumerate(tag):
        if not ch or k >= len(duration):
            continue
        part = line[idx[k]:idx[k + 1]]
        if len(part) == 0:
            continue
        h = float(part[:, 1].max() - part[:, 1].min())
        w = float(part[:, 0].max() - part[:, 0].min())
        c = float((part[:, 1].max() + part[:, 1].min()) / 2.0)
        xmin, xmax = float(part[:, 0].min()), float(part[:, 0].max())
        boxes.append([h, w, c, xmin - x_left])
        chars.append(ch)
        x_left = xmax
    return np.asarray(boxes, dtype=np.float32), chars


def main():
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')

    line_datas = np.load(config['data']['all_datas_npy'], allow_pickle=True)
    if not (0 <= args.writer_index < len(line_datas)):
        raise ValueError('writer_index out of range')
    data = line_datas[args.writer_index]
    n = int(data.get('line_num', 0))
    line_id = int(args.line)
    while line_id < n:
        tag = data.get(f'{line_id}tag')
        if tag and any(tag):
            break
        line_id += 1
    if line_id >= n:
        raise ValueError('no valid line')
    tag = data.get(f'{line_id}tag')
    duration = data.get(f'{line_id}duration')
    traj = data.get(f'{line_id}')
    if tag is None or duration is None or traj is None:
        raise ValueError('invalid line record')

    mydict = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    dictionary = np.load(config['data']['dictionary_npy'], allow_pickle=True).tolist()
    char_boxes = np.load(config['data']['char_boxes_npy'], allow_pickle=True)

    ddpm = DDPM()
    ddpm.setup_diffusion(device)
    ddpm.load_state_dict(torch.load(config['models']['ddpm_ckpt'], map_location='cpu'))
    ddpm.to(device).eval()
    style_en = StyleEncoder()
    style_en.load_state_dict(torch.load(config['models']['style_encoder_ckpt'], map_location='cpu'))
    style_en.to(device).eval()
    box_lstm = BoxLstm(device)
    box_lstm.load_state_dict(torch.load(config['models']['box_lstm_ckpt'], map_location='cpu'))
    box_lstm.to(device).eval()

    style_ref = _style_ref(data)
    if style_ref is None:
        raise ValueError('no style reference')
    ref_t = torch.from_numpy(style_ref).float().to(device).permute(0, 2, 1)
    with torch.no_grad():
        style_features = list(style_en(ref_t))

    labels, durs, chars = _labels(tag, duration, mydict)
    if not labels:
        raise ValueError('no valid chars')
    # 官方 labels 长度：max(120, 当前字长)，pad 到 8 的倍数
    max_len = max(durs)
    total_len = max(120, max_len + (8 - max_len % 8))
    fixed_labels = []
    for lab, d in zip(labels, durs):
        lab = lab + [EOS] * (total_len - len(lab))
        fixed_labels.append(lab[:total_len])
    style_bs = [t.repeat(len(labels), 1, 1) for t in style_features]
    durations = [[d, total_len - d] for d in durs]
    with torch.no_grad():
        trajs = ddpm.generate(fixed_labels, durations, style_bs)

    target, _ = _target_boxes(tag, duration, traj)
    prefix = None
    if args.prefix_len not in ('0', 0):
        if args.prefix_len == 'all':
            p = min(len(target), len(chars))
        else:
            p = min(int(args.prefix_len), len(target), len(chars))
        if p >= 2:
            prefix = target[:p]
    raw_boxes = boxes_from_lstm(
        box_lstm, ''.join(chars), dictionary, char_boxes, device,
        prefix_boxes=prefix,
        prefix_text=''.join(chars)[:0 if prefix is None else len(prefix)],
    )
    bboxes = hwcd_to_bboxes(raw_boxes)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    line = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
    for i in range(len(chars)):
        if i >= len(trajs) or i >= len(bboxes):
            break
        t = trajs[i].permute(1, 0).cpu().numpy()[:durs[i]]
        t[:, 2] = np.sign(t[:, 2])
        t[:, :2] = np.cumsum(t[:, :2], axis=0)
        line = np.concatenate([line, put_char(t, bboxes[i])], axis=0)
    line = line[1:]
    np.save(out / 'line.npy', line)
    draw_line(line, str(out / 'line.png'))
    with open(out / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump({
            'writer_index': args.writer_index,
            'line_id': line_id,
            'text': ''.join(chars),
            'prefix_len': 0 if prefix is None else int(len(prefix)),
            'boxes': [[float(v) for v in b] for b in bboxes],
            'seed': args.seed,
            'num_points': int(len(line)),
        }, f, ensure_ascii=False, indent=2)
    logger.info('saved %s', out)


if __name__ == '__main__':
    main()
