#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按书写者生成页级结果。

- 目标页来自 configs/author_split.yaml：test_page + train_pages，实际存在几页就生成几页；
- 每行目标文本来自 .wptt 行记录，保持原换行；
- 行级参考前缀可选：0 / 10 / all，来自同一页对应行（默认无前缀）；
- 行间缩进/行距用作者 page_stats，按原页结构组装；
- 输出 page_XX.npy + page_XX.json，批量支持断点恢复。
"""

import argparse
import json
import logging
import os
import sys
import time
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
from src.datasets.load_wptt import load_wptt
from src.utils.draw_utils import draw_page

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TYPICAL_CHAR_H = 0.5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--author_ids', default=None, help='逗号分隔 cont 索引；不填 = 全部')
    p.add_argument('--output_dir', default='outputs/spec_pages')
    p.add_argument('--prefix_len', default='0', help='0 / 整数 / all')
    p.add_argument('--page', default=None, help='只生成指定 .wptt 页')
    p.add_argument('--max_pages', type=int, default=0, help='每位作者最多页数；0=实际全部')
    p.add_argument('--max_lines', type=int, default=0, help='每页最多行数；0=全部')
    p.add_argument('--resume', action='store_true', default=True)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--allow_no_reference', action='store_true',
                   help='默认禁止：无 all_datas 官方行参考的页不生成；仅调试时显式允许')
    p.add_argument('--tilt_mode', default='page_stats', choices=['none', 'page_stats', 'fixed'],
                   help='无参考时的行倾斜来源；有参考时始终不倾斜')
    p.add_argument('--tilt_scale', type=float, default=1.0,
                   help='page_stats 倾斜的缩放系数')
    p.add_argument('--tilt_value', type=float, default=0.0,
                   help='tilt_mode=fixed 时使用的倾斜斜率')
    p.add_argument('--tilt_max', type=float, default=0.08,
                   help='无参考倾斜斜率绝对值上限')
    p.add_argument('--indent_jitter', type=float, default=0.02,
                   help='缩进扰动的最大绝对幅度，布局坐标单位')
    p.add_argument('--y_jitter_ratio', type=float, default=0.08,
                   help='行距扰动的最大相对幅度，例如 0.08 表示正负 8 个百分点')
    return p.parse_args()


def _page_texts(wptt):
    return [line.get('text', '') for line in wptt.get('lines', [])]


def _find_all_datas_page(all_datas, target_lines):
    """按整页行文本匹配 all_datas 页；允许少量行文本差异。"""
    target = [t for t in target_lines if t]
    if not target:
        return None
    target_set = set(target)
    best_idx, best_score = None, 0
    for idx, data in enumerate(all_datas):
        n = int(data.get('line_num', 0))
        seq = []
        for k in range(n):
            tag = data.get(f'{k}tag')
            if tag:
                seq.append(''.join(c for c in tag if c))
        score = sum(1 for t in seq if t in target_set)
        if score > best_score:
            best_idx, best_score = idx, score
    if best_idx is None or best_score < max(2, len(target) // 2):
        return None
    return best_idx


def _reference_boxes(data, line_id):
    """从 all_datas 页 line_id 提取 [h,w,center,delta] 与 chars。"""
    n = int(data.get('line_num', 0))
    if not (0 <= line_id < n):
        return None, ''
    tag = data.get(f'{line_id}tag')
    duration = data.get(f'{line_id}duration')
    traj = data.get(f'{line_id}')
    if tag is None or duration is None or traj is None:
        return None, ''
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
        xmin = float(part[:, 0].min())
        xmax = float(part[:, 0].max())
        boxes.append([h, w, c, xmin - x_left])
        chars.append(ch)
        x_left = xmax
    return np.asarray(boxes, dtype=np.float32), ''.join(chars)


def _build_style_ref(writer_chars, seq_len=1000, num_chars=15):
    """与官方 get_style_batch_10 一致：作者 npy 随机取 15 字拼 1000 步。"""
    if len(writer_chars) < num_chars:
        raise ValueError(f'author only has {len(writer_chars)} chars')
    chosen = np.random.choice(len(writer_chars), num_chars, replace=False)
    arr = np.zeros((seq_len, 3), dtype=np.float32)
    total = 0
    for ci in chosen:
        traj = writer_chars[ci][1]
        take = min(len(traj), seq_len - total)
        if take <= 0:
            break
        arr[total:total + take] = traj[:take]
        total += take
        if total >= seq_len:
            break
    if total < seq_len:
        arr[total:, 2] = -1.0
    return arr


def _real_lengths(writer_chars):
    out = {}
    for ch, traj in writer_chars:
        out.setdefault(ch, []).append(len(traj))
    return {c: int(np.median(v)) for c, v in out.items()}


def _gen_chars_variable(text, ddpm, mydict, style_features, device, real_lens):
    """一行内按各字真实长度批量生成。"""
    labels, durations, lens = [], [], []
    for ch in text:
        if ch not in mydict:
            continue
        n = max(8, min(real_lens.get(ch, 57), 112))
        cid = mydict.index(ch)
        labels.append([4053] + [cid] * (n - 2) + [4054] + [4052] * (120 - n))
        durations.append([n, 120 - n])
        lens.append(n)
    if not labels:
        return []
    style_bs = [t.repeat(len(labels), 1, 1) for t in style_features]
    with torch.no_grad():
        trajs = ddpm.generate(labels, durations, style_bs)
    out = []
    for i in range(len(labels)):
        t = trajs[i].permute(1, 0).cpu().numpy()[:lens[i]]
        t[:, 2] = np.sign(t[:, 2])
        t[:, :2] = np.cumsum(t[:, :2], axis=0)
        if len(t) > 0:
            t[-1, 2] = -1.0
        out.append(t)
    return out


def _line_bboxes(page_data, line_id, text, len_prefix, char_count):
    if page_data is None or len_prefix == 0:
        return None, ''
    ref, chars = _reference_boxes(page_data, line_id)
    if ref is None or len(ref) < 2:
        return None, ''
    n = len(text) if len_prefix == 'all' else min(int(len_prefix), len(text), len(ref))
    if n < 2:
        return None, ''
    return ref[:n], chars[:n]


def _valid_page(npy_path, meta_path):
    try:
        if not npy_path.exists() or not meta_path.exists():
            return False
        arr = np.load(npy_path)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
            return False
        with open(meta_path, 'r', encoding='utf-8') as f:
            json.load(f)
        return True
    except Exception:
        return False


def _page_belongs_to_orig(page_path, orig):
    import re
    m = re.match(r'^(\d+)-P\d+', Path(page_path).name, re.IGNORECASE)
    return bool(m and int(m.group(1)) == int(orig))


def _author_page_paths(entry):
    paths = []
    for key in ('test_page', 'train_pages'):
        val = entry.get(key)
        if isinstance(val, list):
            paths.extend(val)
        elif isinstance(val, str):
            paths.append(val)
    seen = set()
    out = []
    for p in paths:
        p = (p or '').replace('\\', '/')
        if p and p not in seen and os.path.exists(p):
            seen.add(p)
            out.append(p)
    return out


def main():
    args = parse_args()
    if args.indent_jitter < 0 or args.y_jitter_ratio < 0 or args.tilt_max < 0:
        raise SystemExit('indent_jitter、y_jitter_ratio、tilt_max 不能为负数')
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    with open('configs/author_split.yaml', 'r', encoding='utf-8') as f:
        author_split = yaml.safe_load(f)
    with open('data/processed/writer_id_map.json', 'r', encoding='utf-8') as f:
        wmap = json.load(f)
    cont_to_orig = {int(k): int(v) for k, v in wmap['cont_to_orig'].items()}

    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')
    mydict = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    dictionary = np.load(config['data']['dictionary_npy'], allow_pickle=True).tolist()
    char_boxes = np.load(config['data']['char_boxes_npy'], allow_pickle=True)
    all_datas = np.load(config['data']['all_datas_npy'], allow_pickle=True)
    datas = np.load('data/processed/datas_full.npy', allow_pickle=True).item()
    page_stats = np.load('data/processed/page_stats.npy', allow_pickle=True).item()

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

    if args.author_ids:
        cont_ids = [int(x) for x in args.author_ids.split(',') if x.strip()]
    else:
        cont_ids = sorted(cont_to_orig)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = blocked = 0

    for cont in cont_ids:
        orig = cont_to_orig.get(cont)
        entry = author_split.get(orig) or author_split.get(str(orig))
        if not entry:
            continue
        pages = [args.page] if args.page else _author_page_paths(entry)
        if args.max_pages > 0:
            pages = pages[:args.max_pages]
        if not pages:
            logger.warning('author %s no existing page', cont)
            continue
        for p in pages:
            if not _page_belongs_to_orig(p, orig):
                logger.error('page %s does not belong to orig=%s', p, orig)
                pages = []
                break
        if not pages:
            continue
        if cont not in datas:
            logger.warning('author %s not in datas npy', cont)
            continue

        style_ref = _build_style_ref(datas[cont])
        ref_t = torch.from_numpy(style_ref[None]).float().to(device).permute(0, 2, 1)
        with torch.no_grad():
            style_features = list(style_en(ref_t))
        real_lens = _real_lengths(datas[cont])

        s = page_stats.get(orig, {})
        y_ratio = float(s.get('y_spacing_mean', 1.85))
        y_std = max(float(s.get('y_spacing_std', 0.15)), 0.05)
        raw_slope = float(s.get('slope_median', 0.0))
        if args.tilt_mode == 'none':
            slope = 0.0
        elif args.tilt_mode == 'fixed':
            slope = float(args.tilt_value)
        else:
            slope = raw_slope * float(args.tilt_scale)
        slope = float(np.clip(slope, -abs(args.tilt_max), abs(args.tilt_max)))
        y_base = y_ratio * TYPICAL_CHAR_H

        avg_w = 0.5
        valid_w = [cb['w'][0] for cb in char_boxes
                   if isinstance(cb, dict) and 'w' in cb and cb['w'][0] > 0]
        if valid_w:
            avg_w = float(np.mean(valid_w))

        for pi, page_path in enumerate(pages):
            page_dir = out_root / f'author_{cont:04d}' / f'page_{pi:02d}'
            npy_path = page_dir / 'page.npy'
            meta_path = page_dir / 'page.json'
            if args.resume and _valid_page(npy_path, meta_path):
                skipped += 1
                continue

            t0 = time.time()
            try:
                wptt = load_wptt(page_path)
                lines = wptt['lines']
                strokes = wptt['strokes']
                if not lines:
                    continue
                target_texts = [line.get('text', '') for line in lines]
                ref_page_idx = _find_all_datas_page(all_datas, target_texts)
                ref_page = all_datas[ref_page_idx] if ref_page_idx is not None else None
                logger.info('cont=%s page=%s lines=%d ref_page=%s',
                            cont, Path(page_path).name, len(lines), ref_page_idx)
                if ref_page is None and not args.allow_no_reference:
                    blocked += 1
                    logger.error('BLOCKED no official all_datas reference: cont=%s page=%s',
                                 cont, page_path)
                    continue

                # 行级缩进
                line_infos = []
                for li, line in enumerate(lines):
                    text = line.get('text', '')
                    idx = [i for i in line.get('stroke_indices', []) if 0 <= i < len(strokes)]
                    if not text or not idx:
                        continue
                    pts = np.concatenate([strokes[i] for i in idx], axis=0)
                    line_infos.append({
                        'text': text,
                        'x_min': float(pts[:, 0].min()),
                        'char_w_px': float((pts[:, 0].max() - pts[:, 0].min()) / max(len(text), 1)),
                        'line_id': li,
                    })
                if not line_infos:
                    continue
                if args.max_lines > 0:
                    line_infos = line_infos[:args.max_lines]
                min_x = min(x['x_min'] for x in line_infos)
                avg_char_w_px = float(np.mean([x['char_w_px'] for x in line_infos]))

                full = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
                y_offset = 0.0
                line_meta = []
                for x in line_infos:
                    text = ''.join(c for c in x['text'] if c in mydict)
                    if not text:
                        continue
                    ref_boxes, ref_chars = _line_bboxes(
                        ref_page, x['line_id'], text, args.prefix_len, len(text)
                    )
                    prefix = ref_boxes if ref_boxes is not None else None
                    boxes = hwcd_to_bboxes(boxes_from_lstm(
                        box_lstm, text, dictionary, char_boxes, device,
                        prefix_boxes=prefix,
                        prefix_text=ref_chars if prefix is not None else None,
                    ))
                    char_trajs = _gen_chars_variable(
                        text, ddpm, mydict, style_features, device, real_lens
                    )
                    indent_chars = (x['x_min'] - min_x) / max(avg_char_w_px, 1.0)
                    indent_base = indent_chars * avg_w
                    indent = max(0.0, indent_base + float(np.random.uniform(
                        -args.indent_jitter, args.indent_jitter
                    )))
                    if args.y_jitter_ratio <= 0:
                        y_step = y_base
                    else:
                        sigma = min(y_std * TYPICAL_CHAR_H, y_base * args.y_jitter_ratio)
                        y_step = float(np.random.normal(y_base, sigma))
                        lo = max(0.0, y_base * (1.0 - args.y_jitter_ratio))
                        hi = y_base * (1.0 + args.y_jitter_ratio)
                        y_step = float(np.clip(y_step, lo, hi))
                    y_step = max(y_step, 0.6)
                    line_start = len(full) - 1
                    line = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
                    char_points = []
                    char_offset = 0
                    for i, ct in enumerate(char_trajs):
                        if i >= len(boxes):
                            break
                        scaled = put_char(ct, boxes[i])
                        # 有参考前缀：不再额外倾斜
                        if prefix is None:
                            xc = (boxes[i][2] + boxes[i][3]) / 2.0
                            scaled[:, 1] += slope * TYPICAL_CHAR_H * xc
                        scaled[:, 0] += indent
                        scaled[:, 1] += y_offset
                        c_start = line_start + char_offset
                        c_end = c_start + len(scaled)
                        line = np.concatenate([line, scaled], axis=0)
                        char_points.append({
                            'char': text[i],
                            'point_start': int(c_start),
                            'point_end': int(c_end),
                            'box': [float(v) for v in boxes[i]],
                        })
                        char_offset += len(scaled)
                    full = np.concatenate([full, line[1:]], axis=0)
                    line_meta.append({
                        'line_id': x['line_id'],
                        'text': text,
                        'prefix_len': 0 if prefix is None else int(len(prefix)),
                        'prefix_chars': ref_chars,
                        'indent': float(indent),
                        'indent_base': float(indent_base),
                        'tilt_slope': float(slope) if prefix is None else 0.0,
                        'y_offset': float(y_offset),
                        'y_step': float(y_step),
                        'point_start': int(line_start),
                        'point_end': int(len(full) - 1),
                        'char_boxes': [[float(v) for v in b] for b in boxes],
                        'char_points': char_points,
                    })
                    y_offset += y_step

                page_dir.mkdir(parents=True, exist_ok=True)
                np.save(npy_path, full[1:])
                meta = {
                    'author_id': cont,
                    'orig_id': orig,
                    'source_page': page_path,
                    'ref_all_datas_page': ref_page_idx,
                    'prefix_len_arg': args.prefix_len,
                    'tilt_mode': args.tilt_mode,
                    'tilt_scale': args.tilt_scale,
                    'tilt_value': args.tilt_value,
                    'tilt_max': args.tilt_max,
                    'indent_jitter': args.indent_jitter,
                    'y_jitter_ratio': args.y_jitter_ratio,
                    'lines': line_meta,
                    'elapsed_sec': round(time.time() - t0, 2),
                }
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
                draw_page(full[1:], str(page_dir / 'page.png'))
                done += 1
                logger.info('saved %s lines=%d', page_dir, len(line_meta))
            except Exception as e:
                failed += 1
                logger.exception('failed cont=%s page=%s: %s', cont, page_path, e)

    status = {
        'done': done,
        'skipped': skipped,
        'failed': failed,
        'blocked_no_reference': blocked,
        'author_ids': cont_ids,
        'output_dir': str(out_root),
        'prefix_len': args.prefix_len,
        'tilt_mode': args.tilt_mode,
        'tilt_scale': args.tilt_scale,
        'tilt_value': args.tilt_value,
        'tilt_max': args.tilt_max,
        'indent_jitter': args.indent_jitter,
        'y_jitter_ratio': args.y_jitter_ratio,
        'max_pages': args.max_pages,
        'max_lines': args.max_lines,
        'resume': bool(args.resume),
    }
    with open(out_root / 'batch_status.json', 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
    logger.info('done=%d skipped=%d failed=%d blocked=%d',
                done, skipped, failed, blocked)
    if blocked:
        # 无官方行参考页按策略禁止生成，用非零退出让批处理显式失败
        raise SystemExit(2)


if __name__ == '__main__':
    main()
