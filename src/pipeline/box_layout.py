#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file: box_layout.py
@description: 官方 Box_Lstm 的条件/无条件布局调用封装。

条件布局对应论文 In-Context：
  - 前 len_prefix 个字符使用真实框作为 prefix；
  - 从第 len_prefix 个字符之后，由 LSTM 自回归生成。
"""

import numpy as np
import torch


def build_ref_seq(text, dictionary, char_boxes, device):
    """构造 (1, L, 6) 字符先验，与官方 get_batch 一致。"""
    ref = np.zeros((1, len(text), 6), dtype=np.float32)
    for i, ch in enumerate(text):
        if ch not in dictionary:
            ref[0, i] = [0.5, 0.05, 0.5, 0.05, 0.5, 0.05]
            continue
        j = dictionary.index(ch)
        ref[0, i, 0] = char_boxes[j]['h'][0]
        ref[0, i, 1] = char_boxes[j]['h'][1]
        ref[0, i, 2] = char_boxes[j]['w'][0]
        ref[0, i, 3] = char_boxes[j]['w'][1]
        ref[0, i, 4] = char_boxes[j]['center'][0]
        ref[0, i, 5] = char_boxes[j]['center'][1]
    return torch.from_numpy(ref).float().to(device)


def boxes_from_lstm(box_lstm, text, dictionary, char_boxes, device,
                    prefix_boxes=None, prefix_text=None):
    """返回 [h, w, center, delta] 形式的框。

    Args:
        prefix_boxes: (P, 4) 的真实前缀框，可来自同一作者的目标行或另一行。
        prefix_text: 与 prefix_boxes 对齐的前缀字符序列。
            前缀时间步使用这些字符类别；第 P 步之后切回目标 text。
            不传时退化为 target text 的前 P 个字符（In-Context-gt）。
    """
    L = len(text)
    if L == 0:
        return np.zeros((0, 4), dtype=np.float32)

    if prefix_boxes is not None and len(prefix_boxes) >= 2:
        prefix = torch.as_tensor(prefix_boxes, dtype=torch.float32, device=device)
        # 全部框都是真实前缀时不需要再跑 LSTM；直接使用真实布局
        if len(prefix) >= L:
            return prefix[:L].cpu().numpy().astype(np.float32)

        P = min(len(prefix), L - 1)
        prefix = prefix[:P]
        if prefix_text is not None:
            if len(prefix_text) < P:
                raise ValueError(f'prefix_text 太短: {len(prefix_text)} < {P}')
            cond_text = prefix_text[:P] + text[P:]
        else:
            cond_text = text
        ref_seq = build_ref_seq(cond_text, dictionary, char_boxes, device)

        target_shift = torch.zeros(1, P, 4, device=device)
        target_shift[:, 1:, :] = prefix[:-1, :].unsqueeze(0)

        # 官方 conditional_generate_boxes：prefix 用参考字符，suffix 用目标字符
        prefix_seq = torch.cat([
            target_shift,
            box_lstm.func_in(ref_seq[:, :P, :]),
        ], dim=-1)

        with torch.no_grad():
            suffix = box_lstm.get_box(ref_seq[:, P:, :], prefix_seq)
        suffix = torch.cat(suffix, dim=0).detach().cpu()[:, 0, :]  # (L-P,4)
        full = torch.cat([prefix.cpu(), suffix], dim=0).numpy()
        return full.astype(np.float32)

    ref_seq = build_ref_seq(text, dictionary, char_boxes, device)

    with torch.no_grad():
        out = box_lstm.get_box(ref_seq)
    full = torch.cat(out, dim=0).detach().cpu().numpy()[:, 0, :]
    return full.astype(np.float32)


def hwcd_to_bboxes(boxes):
    """[h,w,center,delta] -> [ymax,ymin,xmax,xmin]，与官方一致。"""
    bboxes = []
    x_left = 0.0
    for h, w, c, d in boxes:
        xmin = x_left + float(d)
        xmax = xmin + float(w)
        ymax = float(c) + float(h) / 2.0
        ymin = float(c) - float(h) / 2.0
        bboxes.append([ymax, ymin, xmax, xmin])
        x_left = xmax
    return bboxes
