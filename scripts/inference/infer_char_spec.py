#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
独立单字生成入口。

风格参考直接读取作者建好的单字 npy（默认为 data/processed/datas_full.npy），
不读取预生成的 .pt 缓存，也不从文本行拆分。

给定字符类别和作者 npy 中的真实单字参考，生成该字的在线轨迹。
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
from src.pipeline.line_assembler import _generate_char_traj
from src.utils.draw_utils import draw_line

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

STYLE_SEQ_LEN = 1000
CHARS_PER_SAMPLE = 15


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--char', required=True, help='单个目标字符')
    p.add_argument('--author_id', type=int, required=True, help='npy 中的连续索引')
    p.add_argument('--npy', default='data/processed/datas_full.npy',
                   help='作者单字 npy；默认当前选源数据')
    p.add_argument('--active_len', type=int, default=None,
                   help='固定活跃长度；不填时按官方方式取该字真实样本长度')
    p.add_argument('--output_dir', default='outputs/char_spec')
    p.add_argument('--seed', type=int, default=None)
    return p.parse_args()


def build_style_ref(writer_chars, seq_len=STYLE_SEQ_LEN, num_chars=CHARS_PER_SAMPLE):
    """从作者 npy 中随机拼 15 个字，得到风格编码器输入。"""
    if len(writer_chars) < num_chars:
        raise ValueError(f'author has only {len(writer_chars)} chars')
    chosen = np.random.choice(len(writer_chars), num_chars, replace=False)
    temp = np.zeros((seq_len, 3), dtype=np.float32)
    total = 0
    for ci in chosen:
        traj = writer_chars[ci][1]
        take = min(len(traj), seq_len - total)
        if take <= 0:
            break
        temp[total:total + take] = traj[:take]
        total += take
        if total >= seq_len:
            break
    if total < seq_len:
        temp[total:, 2] = -1.0
    return temp[None, ...]


def main():
    args = parse_args()
    if len(args.char) != 1:
        raise ValueError('--char 必须是单个字符')
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')

    mydict = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    if args.char not in mydict:
        raise ValueError(f"'{args.char}' not in mydict")

    npy_path = Path(args.npy)
    if not npy_path.exists():
        raise FileNotFoundError(npy_path)
    data = np.load(npy_path, allow_pickle=True)
    try:
        data = data.item()
    except ValueError:
        pass
    if args.author_id not in data:
        raise KeyError(f'author {args.author_id} not in {npy_path}')
    writer_chars = data[args.author_id]
    logger.info('style npy: %s, author=%s, chars=%d', npy_path, args.author_id, len(writer_chars))

    # 官方 evaluate_char.get_batch：目标字的长度取真实样本长度，而不是固定 57
    if args.active_len is None:
        same = [len(t) for ch, t in writer_chars if ch == args.char]
        active_len = int(np.random.choice(same)) if same else 57
    else:
        active_len = int(args.active_len)
    active_len = max(8, min(active_len, 120 - 8))
    logger.info('target length: %d', active_len)

    # ---- 现场从 npy 构造 style reference ---- #
    style_en = StyleEncoder()
    style_en.load_state_dict(torch.load(config['models']['style_encoder_ckpt'], map_location='cpu'))
    style_en.to(device).eval()
    ref = build_style_ref(writer_chars)
    ref_t = torch.from_numpy(ref).float().to(device).permute(0, 2, 1)
    with torch.no_grad():
        style_features = list(style_en(ref_t))

    ddpm = DDPM()
    ddpm.setup_diffusion(device)
    ddpm.load_state_dict(torch.load(config['models']['ddpm_ckpt'], map_location='cpu'))
    ddpm.to(device).eval()

    traj = _generate_char_traj(
        args.char, ddpm, mydict, style_features, device, active_len
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'char.npy', traj)
    draw_line(traj, str(out / 'char.png'))
    with open(out / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump({
            'char': args.char,
            'author_id': args.author_id,
            'npy': str(npy_path),
            'active_len': int(active_len),
            'seed': args.seed,
            'num_points': int(len(traj)),
        }, f, ensure_ascii=False, indent=2)
    logger.info(f'saved {out}/char.npy')


if __name__ == '__main__':
    main()
