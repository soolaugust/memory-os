#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""capability.py — 认知与能力底座（2026-12-11 建）

只存"高度抽象的认知/能力"，不存事实、不存日志。
判断标准：换一个项目、换一次具体 bug，这条仍然成立，并能改变你的动作。

字段：
  触发  trigger   什么时候该想起它
  判据  rule      一句话可执行的规则
  证据  evidence  来自哪次真实经历（带数字/提交号）
  反例  counter   什么时候它不成立

存储：memory-os 主库，chunk_type='capability'，info_class='semantic'，project='global'。
索引：capabilities/INDEX.md（人读），由 index 命令重建。

用法：
  python3 capability.py add --name "..." --domain kernel --trigger "..." --rule "..." \
      --evidence "..." [--counter "..."]
  python3 capability.py list [--domain kernel]
  python3 capability.py search 锁
  python3 capability.py index
  python3 capability.py seed            # 从 capabilities/seed.json 批量导入
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # aios/memory-os
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

CAP_DIR = ROOT / "capabilities"
INDEX = CAP_DIR / "INDEX.md"
SEED = CAP_DIR / "seed.json"


def _conn():
    from memory_os.store.core import open_db, ensure_schema
    conn = open_db()
    ensure_schema(conn)
    return conn


def _content(name, trigger, rule, evidence, counter):
    return (f"[能力] {name}\n"
            f"触发：{trigger}\n"
            f"判据：{rule}\n"
            f"证据：{evidence}\n"
            f"反例：{counter or '暂无'}")


def add(name, domain, trigger, rule, evidence, counter="", dry=False):
    summary = f"[能力/{domain}] {name}：{rule}"[:120]
    cid = "cap-" + hashlib.md5(summary.encode()).hexdigest()[:12]
    now = datetime.now(timezone.utc).isoformat()
    chunk = {
        "id": cid, "created_at": now, "updated_at": now,
        "project": "global", "source_session": "capability",
        "chunk_type": "capability", "info_class": "semantic",
        "content": _content(name, trigger, rule, evidence, counter)[:2000],
        "summary": summary,
        "tags": json.dumps(["capability", domain], ensure_ascii=False),
        "importance": 0.9, "retrievability": 1.0, "embedding": "[]",
        "access_count": 0, "last_accessed": now, "lru_gen": 0, "oom_adj": -200,
    }
    if dry:
        print(json.dumps(chunk, ensure_ascii=False, indent=1))
        return "dry"
    conn = _conn()
    from memory_os.store.core import already_exists, insert_chunk
    if already_exists(conn, chunk["summary"], "capability"):
        conn.close()
        return "duplicate"
    insert_chunk(conn, chunk)
    conn.commit()
    conn.close()
    return "added"


def rows(domain=None):
    conn = _conn()
    q = "SELECT summary, content, tags FROM memory_chunks WHERE chunk_type='capability'"
    args = []
    if domain:
        q += " AND tags LIKE ?"
        args.append(f'%"{domain}"%')
    q += " ORDER BY created_at DESC"
    out = conn.execute(q, args).fetchall()
    conn.close()
    return out


def index_md():
    data = rows()
    lines = ["# 认知与能力底座", "",
             f"> 共 {len(data)} 条。只收高度抽象、能改变动作的认知；事实与日志不入此层。", ""]
    by_domain = {}
    for summary, content, tags in data:
        try:
            dom = (json.loads(tags or "[]") + ["未分类"])[1]
        except Exception:
            dom = "未分类"
        by_domain.setdefault(dom, []).append((summary, content))
    for dom in sorted(by_domain):
        lines.append(f"## {dom}")
        lines.append("")
        for summary, content in by_domain[dom]:
            name = summary.split("：")[0].replace("[能力/", "").replace("]", "")
            lines.append(f"### {name}")
            lines.append("")
            for ln in content.splitlines()[1:]:
                lines.append(f"- {ln}")
            lines.append("")
    CAP_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.write_text("\n".join(lines), encoding="utf-8")
    return len(data)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--name", required=True)
    a.add_argument("--domain", required=True)
    a.add_argument("--trigger", required=True)
    a.add_argument("--rule", required=True)
    a.add_argument("--evidence", required=True)
    a.add_argument("--counter", default="")
    a.add_argument("--dry", action="store_true")
    l = sub.add_parser("list"); l.add_argument("--domain")
    s = sub.add_parser("search"); s.add_argument("kw")
    sub.add_parser("index")
    sub.add_parser("seed")
    args = ap.parse_args()

    if args.cmd == "add":
        print(add(args.name, args.domain, args.trigger, args.rule, args.evidence, args.counter, args.dry))
    elif args.cmd == "list":
        for summary, content, _ in rows(args.domain):
            print("-", summary)
    elif args.cmd == "search":
        kw = args.kw.lower()
        for summary, content, _ in rows():
            if kw in (summary + content).lower():
                print("-", summary)
    elif args.cmd == "index":
        print(f"indexed {index_md()} entries -> {INDEX}")
    else:
        if not SEED.exists():
            print(f"没有 {SEED}")
            return 2
        items = json.loads(SEED.read_text(encoding="utf-8"))
        stat = {"added": 0, "duplicate": 0}
        for it in items:
            r = add(it["name"], it["domain"], it["trigger"], it["rule"],
                    it["evidence"], it.get("counter", ""))
            stat[r] = stat.get(r, 0) + 1
        print(stat, "indexed", index_md())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
