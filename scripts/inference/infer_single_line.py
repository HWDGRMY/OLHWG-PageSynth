#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file: infer_single_line.py
@description: 单行手写生成推理脚本。
"""

import argparse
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
    parser = argparse.ArgumentParser(description="Single line inference.")
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--text', type=str, required=True)
    parser.add_argument('--author_id', type=int, default=1,
                        help='Which writer style to borrow (default 1).')
    parser.add_argument('--output_dir', type=str, default='outputs/single_line')
    parser.add_argument('--reference_index', type=int, default=None,
                        help='all_datas.npy 中参考行作者索引；提供后启用 In-Context 布局')
    parser.add_argument('--reference_line', type=int, default=0,
                        help='参考行号，默认 0')
    return parser.parse_args()


def _reference_boxes(all_datas, writer_index, line_id=0, max_chars=25):
    """从 all_datas 的参考行提取 [h,w,center,delta] 框。"""
    if writer_index is None or not (0 <= writer_index < len(all_datas)):
        return None
    data = all_datas[writer_index]
    n = int(data.get('line_num', 0))
    if n <= 0:
        return None
    line_id = int(line_id) % n
    tag = data.get(f'{line_id}tag')
    duration = data.get(f'{line_id}duration')
    traj = data.get(f'{line_id}')
    if tag is None or duration is None or traj is None:
        return None
    tag = tag[:max_chars]
    duration = duration[:max_chars]
    idx = np.cumsum([0] + list(duration))
    line = np.asarray(traj, dtype=np.float32).copy()
    line[:, 0:2] = np.cumsum(line[:, 0:2], axis=0)
    boxes = []
    x_left = 0.0
    for k, ch in enumerate(tag):
        if not ch:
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
        x_left = xmax
    return np.asarray(boxes, dtype=np.float32)


def main():
    args = parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ---- 加载模型 ---- #
    logger.info("Loading models...")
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

    mydict = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    dictionary = np.load(config['data']['dictionary_npy'], allow_pickle=True).tolist()
    char_boxes = np.load(config['data']['char_boxes_npy'], allow_pickle=True)

    reference_boxes = None
    if args.reference_index is not None:
        all_datas_path = Path(config['data']['all_datas_npy'])
        if all_datas_path.exists():
            all_datas = np.load(all_datas_path, allow_pickle=True)
            reference_boxes = _reference_boxes(
                all_datas, args.reference_index, args.reference_line
            )
            del all_datas
            if reference_boxes is None or len(reference_boxes) < 2:
                logger.warning("参考行无效，回退无 prefix 布局")
                reference_boxes = None
        else:
            logger.warning(f"参考行数据不存在: {all_datas_path}，回退无 prefix 布局")

    # ---- 借用某个作者的风格缓存 ---- #
    style_cache = Path(config['paths']['style_cache_dir']) / f"{args.author_id}.pt"
    if not style_cache.exists():
        logger.warning(f"Style cache {style_cache} missing, using None (may fail).")
        style_features = None
    else:
        style_features = [t.to(device) for t in torch.load(style_cache, map_location='cpu')]
        logger.info(f"Borrowed style from writer {args.author_id}.")

    # ---- 布局 + 生成 ---- #
    text = ''.join(c for c in args.text if c in mydict)
    if not text:
        raise ValueError("No valid characters in text for mydict")
    prefix = reference_boxes[:10] if reference_boxes is not None else None
    raw_boxes = boxes_from_lstm(
        box_lstm, text, dictionary, char_boxes, device,
        prefix_boxes=prefix,
    )
    bboxes = hwcd_to_bboxes(raw_boxes)

    logger.info(f"Generating line: {text}")
    with torch.no_grad():
        traj = generate_line(
            text=text,
            ddpm=ddpm,
            style_encoder=style_en,
            box_lstm=box_lstm,
            device=device,
            mydict=mydict,
            style_features=style_features,
            y_offset=0.0,
            bboxes=bboxes,
        )

    save_path = Path(args.output_dir) / "generated_line.png"
    draw_line(traj, str(save_path))
    logger.info(f"Saved to {save_path}")


if __name__ == '__main__':
    main()