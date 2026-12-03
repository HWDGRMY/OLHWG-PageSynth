#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file: task_store.py
@description: 基于 SQLite 的批量任务状态存储。

主进程独占数据库连接；worker 只接收任务，不直接写数据库。
"""

import pickle
import sqlite3
import time
from pathlib import Path


class TaskStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY,
                cont_idx INTEGER NOT NULL,
                orig_id INTEGER NOT NULL,
                test_page TEXT NOT NULL,
                ref_boxes BLOB,
                max_lines INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                lease_until REAL NOT NULL DEFAULT 0,
                npy TEXT,
                meta TEXT,
                error TEXT
            )
        ''')
        self.conn.commit()

    def add(self, tasks):
        rows = []
        for t in tasks:
            rows.append((
                int(t['id']), int(t['cont_idx']), int(t['orig_id']), t['test_page'],
                pickle.dumps(t['ref_boxes']) if t.get('ref_boxes') is not None else None,
                int(t.get('max_lines', 0)),
            ))
        with self.conn:
            self.conn.executemany(
                'INSERT OR IGNORE INTO tasks '
                '(id, cont_idx, orig_id, test_page, ref_boxes, max_lines) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                rows,
            )

    def reset_running(self):
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status='pending', lease_until=0 "
                "WHERE status='running'"
            )

    def reset_done_missing(self, validator):
        """若数据库标记 done 但结果文件缺失/损坏，则重新排队。"""
        rows = self.conn.execute(
            "SELECT id, npy, meta FROM tasks WHERE status='done'"
        ).fetchall()
        bad = []
        for task_id, npy, meta in rows:
            if not npy or not meta or not validator(Path(npy), Path(meta)):
                bad.append(int(task_id))
        if bad:
            with self.conn:
                self.conn.executemany(
                    "UPDATE tasks SET status='pending', attempts=0, "
                    "lease_until=0, error=NULL WHERE id=?",
                    [(task_id,) for task_id in bad],
                )
        return len(bad)

    def reset_all(self):
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status='pending', attempts=0, "
                "lease_until=0, error=NULL"
            )

    def retry_failed(self, max_attempts=3):
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status='pending', lease_until=0 "
                "WHERE status='failed' AND attempts < ?",
                (int(max_attempts),),
            )

    def claim_next(self, lease_sec=900):
        now = time.time()
        with self.conn:
            self.conn.execute('BEGIN IMMEDIATE')
            row = self.conn.execute(
                "SELECT id, cont_idx, orig_id, test_page, ref_boxes, max_lines "
                "FROM tasks WHERE status='pending' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                self.conn.commit()
                return None
            self.conn.execute(
                "UPDATE tasks SET status='running', attempts=attempts+1, "
                "lease_until=? WHERE id=? AND status='pending'",
                (now + lease_sec, row[0]),
            )
            self.conn.commit()
        return {
            'id': row[0],
            'cont_idx': row[1],
            'orig_id': row[2],
            'test_page': row[3],
            'ref_boxes': pickle.loads(row[4]) if row[4] else None,
            'max_lines': row[5],
        }

    def mark_done(self, task_id, npy_path, meta_path, elapsed):
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status='done', lease_until=0, error=NULL, "
                "npy=?, meta=?, attempts=attempts "
                "WHERE id=?",
                (str(npy_path), str(meta_path), int(task_id)),
            )

    def mark_failed(self, task_id, error):
        with self.conn:
            self.conn.execute(
                "UPDATE tasks SET status='failed', lease_until=0, error=? "
                "WHERE id=?",
                (str(error)[:2000], int(task_id)),
            )

    def counts(self):
        out = {}
        for status, n in self.conn.execute(
            "SELECT status, COUNT(*) FROM tasks GROUP BY status"
        ):
            out[status] = int(n)
        return out

    def total(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])

    def close(self):
        self.conn.close()
