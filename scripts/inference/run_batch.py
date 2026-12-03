#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file: run_batch.py
@description: 批量生成 1020 位作者的整页结果。
              - 支持按作者并行
              - 支持断点续传与任务状态
              - 原子保存 .npy/.json 结果
"""

import argparse
import atexit
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.models.unet_ddpm import DDPM
from src.models.style_encoder import StyleEncoder
from src.models.box_lstm import BoxLstm
from src.pipeline.box_layout import boxes_from_lstm, hwcd_to_bboxes
from src.pipeline.task_store import TaskStore
from src.datasets.load_wptt import load_wptt

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(process)d] %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

EOS, SOS, END = 4052, 4053, 4054
CHAR_SEQ_LEN = 120
TYPICAL_CHAR_H = 0.5

# ============================================================
# 全局 worker 状态（每个子进程独立一份）
# ============================================================
_WORKER = {}


def _load_datas_dict(path):
    arr = np.load(path, allow_pickle=True)
    try:
        obj = arr.item()
    except ValueError:
        obj = arr
    if isinstance(obj, dict):
        return {int(k): v for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return {i: v for i, v in enumerate(obj)}
    raise ValueError(f"Unexpected datas type: {type(obj)}")


def _init_worker(config_path):
    """子进程启动时执行一次：加载模型与数据到 _WORKER。"""
    _WORKER.clear()

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    _WORKER['config'] = config

    device = torch.device(config['generation']['device']
                          if torch.cuda.is_available() else 'cpu')
    _WORKER['device'] = device

    ddpm = DDPM()
    ddpm.setup_diffusion(device)
    ddpm.load_state_dict(torch.load(config['models']['ddpm_ckpt'], map_location='cpu'))
    ddpm.to(device).eval()
    _WORKER['ddpm'] = ddpm

    style_en = StyleEncoder()
    style_en.load_state_dict(torch.load(config['models']['style_encoder_ckpt'], map_location='cpu'))
    style_en.to(device).eval()
    _WORKER['style_en'] = style_en

    box_lstm = BoxLstm(device)
    box_lstm.load_state_dict(torch.load(config['models']['box_lstm_ckpt'], map_location='cpu'))
    box_lstm.to(device).eval()
    _WORKER['box_lstm'] = box_lstm

    _WORKER['dictionary'] = np.load(config['data']['dictionary_npy'], allow_pickle=True).tolist()
    _WORKER['mydict'] = np.load(config['data']['mydict_npy'], allow_pickle=True).tolist()
    _WORKER['char_boxes'] = np.load(config['data']['char_boxes_npy'], allow_pickle=True)
    _WORKER['datas_dict'] = _load_datas_dict('data/processed/datas_full.npy')

    ps_path = Path('data/processed/page_stats.npy')
    _WORKER['page_stats'] = np.load(ps_path, allow_pickle=True).item() if ps_path.exists() else {}

    with open('configs/author_split.yaml', 'r', encoding='utf-8') as f:
        _WORKER['author_split'] = yaml.safe_load(f)

    with open('data/processed/writer_id_map.json', 'r', encoding='utf-8') as f:
        wmap = json.load(f)
    _WORKER['cont_to_orig'] = wmap['cont_to_orig']

    logger.info(f"Worker init done on {device}")


# ============================================================
# 单字/布局核心函数
# ============================================================
def _predict_boxes(text, dictionary, char_boxes, box_lstm, device,
                   prefix_boxes=None):
    boxes = boxes_from_lstm(
        box_lstm, text, dictionary, char_boxes, device,
        prefix_boxes=prefix_boxes,
    )
    return hwcd_to_bboxes(boxes)


def _reference_boxes_from_line(tag, duration, traj, max_chars=25):
    """从 all_datas 的一条真实行提取 [h,w,center,delta] 框。"""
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


def _build_reference_index(all_datas):
    """按行文本建立 all_datas 索引，供批量任务匹配参考行。"""
    index = {}
    for writer_index, data in enumerate(all_datas):
        line_num = int(data.get('line_num', 0))
        for line_id in range(line_num):
            tag = data.get(f'{line_id}tag')
            if not tag:
                continue
            text = ''.join(c for c in tag if c)
            if len(text) >= 10:
                index.setdefault(text, []).append((writer_index, line_id))
    return index


def _find_reference_boxes(all_datas, text_index, test_page):
    """从测试页文本中查找同文本参考行，返回其真实框。"""
    try:
        page = load_wptt(test_page)
    except Exception:
        return None

    texts = []
    for line in page.get('lines', []):
        text = ''.join(c for c in line.get('text', '') if c)
        if len(text) >= 10:
            texts.append(text)
    for text in sorted(set(texts), key=len, reverse=True):
        for writer_index, line_id in text_index.get(text, []):
            data = all_datas[writer_index]
            tag = data.get(f'{line_id}tag')
            duration = data.get(f'{line_id}duration')
            traj = data.get(f'{line_id}')
            if tag is None or duration is None or traj is None:
                continue
            boxes = _reference_boxes_from_line(tag, duration, traj)
            if len(boxes) >= 10:
                return boxes
    return None


def _cleanup_temp_files(output_dir):
    """清理上次进程中断遗留的临时结果。"""
    for p in Path(output_dir).glob('.author_*'):
        if '.tmp.' in p.name:
            try:
                p.unlink()
            except OSError:
                pass


def _valid_outputs(npy_path, meta_path):
    """仅当 npy/json 均存在且可解析时视为完成。"""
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


def _build_real_lengths(datas_dict, cont_idx):
    real_lens = {}
    if cont_idx not in datas_dict:
        return real_lens
    for item in datas_dict[cont_idx]:
        char, traj = item[0], item[1]
        real_lens.setdefault(char, []).append(len(traj))
    return {c: int(np.median(v)) for c, v in real_lens.items()}


def _gen_char_trajs_batch(text, ddpm, mydict, style_features, device,
                          real_lens, L=CHAR_SEQ_LEN, default_len=57):
    ddpm.eval()
    labels, durations, char_lens = [], [], []
    for ch in text:
        if ch not in mydict:
            continue
        cid = mydict.index(ch)
        char_len = real_lens.get(ch, default_len)
        char_len = max(8, min(char_len, L - 8))
        pad_len = L - char_len
        labels.append([SOS] + [cid] * (char_len - 2) + [END] + [EOS] * pad_len)
        durations.append([char_len, pad_len])
        char_lens.append(char_len)

    if not labels:
        return []

    bs = len(labels)
    style_bs = [t.repeat(bs, 1, 1) for t in style_features]
    with torch.no_grad():
        trajs = ddpm.generate(labels, durations, style_bs)

    out = []
    for i in range(bs):
        traj = trajs[i].permute(1, 0).cpu().numpy()[:char_lens[i]]
        traj[:, 2] = np.sign(traj[:, 2])
        traj[:, 0:2] = np.cumsum(traj[:, 0:2], axis=0)
        out.append(traj)
    return out


def _put_char(traj, bbox):
    ymax, ymin, xmax, xmin = bbox
    traj = traj.copy().astype(np.float32)
    xr = max(traj[:, 0].max() - traj[:, 0].min(), 1e-6)
    yr = max(traj[:, 1].max() - traj[:, 1].min(), 1e-6)
    traj[:, 0] = (traj[:, 0] - traj[:, 0].min()) / xr * (xmax - xmin) + xmin
    traj[:, 1] = (traj[:, 1] - traj[:, 1].min()) / yr * (ymax - ymin) + ymin
    return traj


# ============================================================
# 单作者处理
# ============================================================
def _process_one_author(task):
    """处理单个作者。返回 (cont_idx, orig_id, ok, msg, elapsed_sec)。"""
    cont_idx, orig_id, test_page, output_dir, resume, ref_boxes, max_lines = task

    output_dir = Path(output_dir)
    save_npy = output_dir / f"author_{cont_idx:04d}.npy"
    save_meta = output_dir / f"author_{cont_idx:04d}.json"

    # 只有结果可解析时才跳过；坏文件会重新生成
    if resume and _valid_outputs(save_npy, save_meta):
        return (cont_idx, orig_id, True, "skipped", 0.0)

    t0 = time.time()
    try:
        device = _WORKER['device']

        # 1) 风格特征
        cache = Path(_WORKER['config']['paths']['style_cache_dir']) / f"{cont_idx}.pt"
        if not cache.exists():
            return (cont_idx, orig_id, False, "style cache missing", time.time() - t0)
        style_features = [t.to(device) for t in torch.load(cache, map_location='cpu')]

        # 2) 从测试页提取每行文本与缩进
        if not os.path.exists(test_page):
            return (cont_idx, orig_id, False, f"test_page missing: {test_page}", time.time() - t0)
        wptt = load_wptt(test_page)
        strokes = wptt['strokes']
        lines_info = []
        for line in wptt['lines']:
            t = line.get('text', '')
            if not t or not t.strip():
                continue
            idx_list = line['stroke_indices']
            line_strokes = [strokes[i] for i in idx_list if 0 <= i < len(strokes)]
            if not line_strokes:
                continue
            pts = np.concatenate(line_strokes, axis=0)
            x_min = float(pts[:, 0].min())
            line_width = float(pts[:, 0].max() - pts[:, 0].min())
            char_w_px = line_width / max(len(t), 1)
            lines_info.append({'text': t, 'x_min': x_min, 'char_w_px': char_w_px})

        if not lines_info:
            return (cont_idx, orig_id, False, "no valid lines", time.time() - t0)

        if max_lines and max_lines > 0:
            lines_info = lines_info[:max_lines]

        prefix = ref_boxes[:10] if ref_boxes is not None and len(ref_boxes) >= 2 else None

        min_x = min(info['x_min'] for info in lines_info)
        avg_w_px = float(np.mean([info['char_w_px'] for info in lines_info]))
        for info in lines_info:
            info['indent_chars'] = (info['x_min'] - min_x) / max(avg_w_px, 1.0)

        # 3) 页面级统计
        ps = _WORKER['page_stats']
        if orig_id in ps:
            s = ps[orig_id]
            y_spacing_ratio, y_spacing_std = s['y_spacing_mean'], max(s['y_spacing_std'], 0.05)
            line_slope = s['slope_median']
        else:
            y_spacing_ratio, y_spacing_std, line_slope = 1.85, 0.15, 0.0

        y_step_base = y_spacing_ratio * TYPICAL_CHAR_H
        y_step_std = y_spacing_std * TYPICAL_CHAR_H

        # 4) 逐行生成
        real_lens = _build_real_lengths(_WORKER['datas_dict'], cont_idx)
        valid_widths = [cb['w'][0] for cb in _WORKER['char_boxes']
                        if isinstance(cb, dict) and 'w' in cb and cb['w'][0] > 0]
        avg_char_w = float(np.mean(valid_widths)) if valid_widths else 0.5

        full_page = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
        y_offset = 0.0
        for info in lines_info:
            line_text = info['text']
            line_indent = info['indent_chars'] * avg_char_w

            boxes = _predict_boxes(line_text, _WORKER['dictionary'], _WORKER['char_boxes'],
                                   _WORKER['box_lstm'], device, prefix_boxes=prefix)
            char_trajs = _gen_char_trajs_batch(line_text, _WORKER['ddpm'], _WORKER['mydict'],
                                                style_features, device, real_lens)
            y_step = max(float(np.random.normal(y_step_base, y_step_std)), 0.6)

            line_traj = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
            for i, ct in enumerate(char_trajs):
                if i >= len(boxes):
                    break
                scaled = _put_char(ct, boxes[i])
                x_center = (boxes[i][2] + boxes[i][3]) / 2
                scaled[:, 1] += line_slope * TYPICAL_CHAR_H * x_center
                scaled[:, 0] += line_indent
                scaled[:, 1] += y_offset
                line_traj = np.concatenate([line_traj, scaled], axis=0)

            full_page = np.concatenate([full_page, line_traj[1:]], axis=0)
            y_offset += y_step

        # 5) 原子保存：先写临时文件，校验后再替换最终文件
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = output_dir / f".author_{cont_idx:04d}.tmp.{os.getpid()}.npy"
        tmp_meta = output_dir / f".author_{cont_idx:04d}.json.tmp.{os.getpid()}"
        try:
            np.save(tmp_npy, full_page[1:])
            with open(tmp_meta, 'w', encoding='utf-8') as f:
                json.dump({
                    'cont_idx': cont_idx,
                    'orig_id': orig_id,
                    'test_page': test_page,
                    'num_lines': len(lines_info),
                    'num_chars': int(sum(len(info['text']) for info in lines_info)),
                    'elapsed_sec': round(time.time() - t0, 2),
                }, f, ensure_ascii=False, indent=2)

            check = np.load(tmp_npy)
            if check.ndim != 2 or check.shape[1] != 3 or len(check) == 0:
                raise ValueError("generated npy is empty or malformed")
            os.replace(tmp_npy, save_npy)
            os.replace(tmp_meta, save_meta)
        finally:
            for p in (tmp_npy, tmp_meta):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

        return (cont_idx, orig_id, True, "ok", time.time() - t0)
    except Exception as e:
        import traceback
        return (cont_idx, orig_id, False,
                f"{type(e).__name__}: {e}\n{traceback.format_exc()[:400]}",
                time.time() - t0)


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--n_workers', type=int, default=1,
                        help="并行 worker 数。GPU 已饱和时增加无效，建议 1~3")
    parser.add_argument('--output_dir', default='outputs/fake_pages')
    parser.add_argument('--author_ids', type=str, default=None,
                        help="逗号分隔的连续索引，例如 '0,1,2'；不填则处理全部 1020 位")
    # 断点续传开关
    parser.add_argument('--resume', type=lambda x: str(x).lower() in ('true', '1', 'yes'),
                        default=True, help="是否开启断点续传（跳过已有完整结果），默认 True")
    parser.add_argument('--no_reference', action='store_true',
                        help="禁用参考行 prefix，回退无 prefix 布局")
    parser.add_argument('--max_lines', type=int, default=0,
                        help="每位作者最多生成的行数；0 表示全部（用于小规模测试）")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    _cleanup_temp_files(args.output_dir)

    # 单输出目录只允许一个调度器，避免两个批次重复生成
    lock_path = Path(args.output_dir) / '.batch.lock'
    try:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, str(os.getpid()).encode('ascii'))
    except FileExistsError:
        logger.error(f"输出目录已被占用: {lock_path}；请确认没有其他 05 进程在运行")
        return

    def _release_lock():
        try:
            os.close(lock_fd)
        except OSError:
            pass
        try:
            lock_path.unlink()
        except OSError:
            pass

    atexit.register(_release_lock)

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    all_datas = None
    reference_index = None
    if not args.no_reference:
        all_datas_path = Path(config['data']['all_datas_npy'])
        if all_datas_path.exists():
            logger.info(f"加载参考行数据: {all_datas_path}")
            all_datas = np.load(all_datas_path, allow_pickle=True)
            reference_index = _build_reference_index(all_datas)
            logger.info(f"参考行文本索引: {len(reference_index)} 条")
        else:
            logger.warning(f"参考行数据不存在: {all_datas_path}，回退无 prefix 布局")

    # 构造任务列表
    with open('data/processed/writer_id_map.json', 'r', encoding='utf-8') as f:
        wmap = json.load(f)
    cont_to_orig = {int(k): int(v) for k, v in wmap['cont_to_orig'].items()}

    with open('configs/author_split.yaml', 'r', encoding='utf-8') as f:
        author_split = yaml.safe_load(f)

    if args.author_ids:
        cont_ids = [int(x.strip()) for x in args.author_ids.split(',') if x.strip()]
    else:
        cont_ids = sorted(cont_to_orig.keys())

    tasks = []
    ref_count = 0
    for cont_idx in cont_ids:
        orig_id = cont_to_orig.get(cont_idx)
        if orig_id is None:
            continue
        entry = author_split.get(orig_id) or author_split.get(str(orig_id))
        if not entry:
            continue
        test_page = (entry.get('test_page') or '').replace('\\', '/')
        if not test_page:
            continue

        ref_boxes = None
        if reference_index is not None:
            ref_boxes = _find_reference_boxes(all_datas, reference_index, test_page)
            if ref_boxes is not None:
                ref_count += 1

        tasks.append({
            'id': cont_idx,
            'cont_idx': cont_idx,
            'orig_id': orig_id,
            'test_page': test_page,
            'ref_boxes': ref_boxes,
            'max_lines': args.max_lines,
        })

    if all_datas is not None:
        del all_datas, reference_index

    store = TaskStore(Path(args.output_dir) / '.tasks.sqlite')
    try:
        store.add(tasks)
        if args.resume:
            store.reset_done_missing(_valid_outputs)
            store.reset_running()
            store.retry_failed(max_attempts=3)
        else:
            store.reset_all()

        total = store.total()
        logger.info(
            f"任务总数: {total}  |  参考行: {ref_count}  |  "
            f"worker 数: {args.n_workers}  |  断点续传: {args.resume}"
        )

        t0 = time.time()
        fail_msgs = []
        pbar = tqdm(total=total, desc="Generating")
        n_workers = max(1, int(args.n_workers))

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(args.config,),
        ) as ex:
            in_flight = {}
            while True:
                while len(in_flight) < n_workers * 2:
                    t = store.claim_next()
                    if t is None:
                        break
                    worker_task = (
                        t['cont_idx'], t['orig_id'], t['test_page'],
                        args.output_dir, args.resume, t['ref_boxes'], t['max_lines'],
                    )
                    fut = ex.submit(_process_one_author, worker_task)
                    in_flight[fut] = t

                if not in_flight:
                    break

                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    t = in_flight.pop(fut)
                    try:
                        cont_idx, orig_id, success, msg, elapsed = fut.result()
                    except Exception as e:
                        store.mark_failed(t['id'], f'{type(e).__name__}: {e}')
                        fail_msgs.append((t['cont_idx'], t['orig_id'], str(e)))
                        logger.error(f"cont_idx={t['cont_idx']} orig_id={t['orig_id']} failed: {e}")
                        pbar.update(1)
                        continue

                    if success:
                        store.mark_done(
                            t['id'],
                            Path(args.output_dir) / f"author_{t['cont_idx']:04d}.npy",
                            Path(args.output_dir) / f"author_{t['cont_idx']:04d}.json",
                            elapsed,
                        )
                    else:
                        store.mark_failed(t['id'], msg)
                        fail_msgs.append((cont_idx, orig_id, msg))
                        logger.error(f"cont_idx={cont_idx} orig_id={orig_id} failed: {msg}")
                    pbar.update(1)

        pbar.close()
        total_time = time.time() - t0
        counts = store.counts()
        done = counts.get('done', 0)
        failed = counts.get('failed', 0)
        pending = counts.get('pending', 0) + counts.get('running', 0)
        logger.info("\n===== 完成 =====")
        logger.info(f"完成: {done}, 失败: {failed}, 未处理: {pending}")
        logger.info(f"总耗时: {total_time/60:.1f} 分钟")

        if fail_msgs:
            fail_log = Path(args.output_dir) / '_failed.json'
            with open(fail_log, 'w', encoding='utf-8') as f:
                json.dump(
                    [{'cont_idx': c, 'orig_id': o, 'msg': m} for c, o, m in fail_msgs],
                    f, ensure_ascii=False, indent=2,
                )
            logger.info(f"失败详情: {fail_log}")
        else:
            fail_log = Path(args.output_dir) / '_failed.json'
            if fail_log.exists():
                fail_log.unlink()
    finally:
        store.close()


if __name__ == '__main__':
    main()
