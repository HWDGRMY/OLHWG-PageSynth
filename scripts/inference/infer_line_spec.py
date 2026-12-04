#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
独立行级生成入口。

- 目标字符序列由 --text 指定；
- 前缀可由 --prefix_npz 直接提供（boxes + chars），或从 all_datas 的参考行提取；
- --prefix_len 支持 0 / 10 / all；
- 前缀框与字符序列必须对齐；
- 输出 line.npy、line.png、meta.json，供页级或 .wptt 转换使用。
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
from src.pipeline.line_assembler import generate_line
from src.utils.draw_utils import draw_line

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--text', required=True, help='目标字符序列；不允许换行')
    p.add_argument('--author_id', type=int, required=True, help='风格缓存连续索引')
    p.add_argument('--output_dir', default='outputs/line_spec')
    p.add_argument('--prefix_npz', default=None,
                   help='可选 .npz：boxes (P,4) 与 chars (P,)；boxes 为 [h,w,center,delta]')
    p.add_argument('--reference_page', type=int, default=None,
                   help='可选 all_datas 页索引；从该页提取参考行')
    p.add_argument('--reference_line', type=int, default=0)
    p.add_argument('--prefix_len', default='10',
                   help='0、整数或 all；最终不超过目标字符数')
    p.add_argument('--seed', type=int, default=None)
    return p.parse_args()


def _reference_line_boxes(page, line_id):
    """从 all_datas 页的一条行提取 [h,w,center,delta] 与字符。"""
    n = int(page.get('line_num', 0))
    if n <= 0 or not (0 <= line_id < n):
        return None, ''
    tag = page.get(f'{line_id}tag')
    duration = page.get(f'{line_id}duration')
    traj = page.get(f'{line_id}')
    if tag is None or duration is None or traj is None:
        return None, ''

    idx = np.cumsum([0] + list(duration))
    line = np.asarray(traj, dtype=np.float32).copy()
    line[:, :2] = np.cumsum(line[:, :2], axis=0)

    boxes = []
    chars = []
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
        xmin = float(part[:, 0].min())
        xmax = float(part[:, 0].max())
        boxes.append([h, w, c, xmin - x_left])
        chars.append(ch)
        x_left = xmax
    return np.asarray(boxes, dtype=np.float32), ''.join(chars)


def _line_style_ref(page):
    """官方 generate_line.get_style_ref：从一行真实轨迹取前 1000 点。"""
    if page is None:
        return None
    n = int(page.get('line_num', 0))
    best = None
    best_len = -1
    for k in range(n):
        traj = page.get(f'{k}')
        if traj is None:
            continue
        if len(traj) > best_len:
            best, best_len = traj, len(traj)
    if best is None:
        return None
    arr = np.zeros((1000, 3), dtype=np.float32)
    take = min(1000, len(best))
    arr[:take] = np.asarray(best[:take], dtype=np.float32)
    arr[take:, 2] = -1.0
    return arr[None, ...]


def _load_prefix(args, target_chars):
    """返回 (boxes, chars, source)。prefix_len=0 返回 (None, '', 'none')。"""
    if args.prefix_len in ('0', 0):
        return None, '', 'none'

    if args.prefix_npz:
        z = np.load(args.prefix_npz, allow_pickle=True)
        boxes = np.asarray(z['boxes'], dtype=np.float32)
        chars = ''.join(str(c) for c in z['chars'])
        source = args.prefix_npz
    elif args.reference_page is not None:
        all_datas = np.load('data/processed/all_datas.npy', allow_pickle=True)
        if not (0 <= args.reference_page < len(all_datas)):
            raise ValueError(f'reference_page 越界: {args.reference_page}')
        boxes, chars = _reference_line_boxes(all_datas[args.reference_page], args.reference_line)
        source = f'all_datas[{args.reference_page}].line[{args.reference_line}]'
        if boxes is None or len(boxes) == 0:
            raise ValueError('参考行没有有效框')
    else:
        raise ValueError('--prefix_len 非 0 时必须提供 --prefix_npz 或 --reference_page')

    if len(boxes) != len(chars):
        raise ValueError(f'prefix boxes/chars 不对齐: {len(boxes)} vs {len(chars)}')
    if args.prefix_len == 'all':
        n = min(len(boxes), len(target_chars))
    else:
        n = min(int(args.prefix_len), len(boxes), len(target_chars))
    if n < 2:
        return None, '', 'none'
    return boxes[:n], chars[:n], source


def main():
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')

    mydict = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    dictionary = np.load(config['data']['dictionary_npy'], allow_pickle=True).tolist()
    char_boxes = np.load(config['data']['char_boxes_npy'], allow_pickle=True)

    chars = [c for c in args.text if c in mydict]
    if not chars:
        raise ValueError('目标文本中没有 mydict 字符')
    text = ''.join(chars)

    prefix_boxes, prefix_chars, prefix_source = _load_prefix(args, text)

    ddpm = DDPM()
    ddpm.setup_diffusion(device)
    ddpm.load_state_dict(torch.load(config['models']['ddpm_ckpt'], map_location='cpu'))
    ddpm.to(device).eval()

    style_en = StyleEncoder()
    style_en.load_state_dict(torch.load(config['models']['style_encoder_ckpt'], map_location='cpu'))
    style_en.to(device).eval()

    style_features = None
    if args.reference_page is not None:
        all_datas = np.load('data/processed/all_datas.npy', allow_pickle=True)
        if 0 <= args.reference_page < len(all_datas):
            style_ref = _line_style_ref(all_datas[args.reference_page])
            if style_ref is not None:
                ref_t = torch.from_numpy(style_ref).float().to(device).permute(0, 2, 1)
                with torch.no_grad():
                    style_features = list(style_en(ref_t))
    if style_features is None:
        cache = Path(config['paths']['style_cache_dir']) / f'{args.author_id}.pt'
        if not cache.exists():
            raise FileNotFoundError(f'style cache missing: {cache}')
        style_features = [t.to(device) for t in torch.load(cache, map_location='cpu')]

    box_lstm = BoxLstm(device)
    box_lstm.load_state_dict(torch.load(config['models']['box_lstm_ckpt'], map_location='cpu'))
    box_lstm.to(device).eval()

    raw_boxes = boxes_from_lstm(
        box_lstm, text, dictionary, char_boxes, device,
        prefix_boxes=prefix_boxes,
        prefix_text=prefix_chars if prefix_boxes is not None else None,
    )
    bboxes = hwcd_to_bboxes(raw_boxes)

    with torch.no_grad():
        traj = generate_line(
            text=text, ddpm=ddpm, style_encoder=style_en, box_lstm=box_lstm,
            device=device, mydict=mydict, style_features=style_features,
            y_offset=0.0, bboxes=bboxes,
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'line.npy', traj)
    draw_line(traj, str(out / 'line.png'))
    meta = {
        'text': text,
        'author_id': args.author_id,
        'prefix_source': prefix_source,
        'prefix_len_used': 0 if prefix_boxes is None else int(len(prefix_boxes)),
        'prefix_chars': prefix_chars,
        'prefix_boxes': [] if prefix_boxes is None else prefix_boxes.tolist(),
        'boxes': [[float(v) for v in b] for b in bboxes],
        'seed': args.seed,
        'num_points': int(len(traj)),
    }
    with open(out / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info(f'saved {out}/line.npy, prefix={prefix_source}, P={meta["prefix_len_used"]}')


if __name__ == '__main__':
    main()
