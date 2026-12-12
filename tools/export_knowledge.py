"""memory_chunks <-> jsonl：知识库的可 diff、可入 git 的导出。

只导知识本体（chunks），不导运行时状态（recall_traces / dmesg / shm_segments）。
embedding 不进 jsonl（体积大且可重算）。

    python3 export_knowledge.py export --out DIR
    python3 export_knowledge.py import --src FILE
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

DB = Path.home() / ".claude/memory-os/store.db"

# 顺序稳定 -> diff 稳定
FIELDS = [
    "id", "created_at", "updated_at", "chunk_type", "info_class", "project",
    "source_session", "summary", "content", "tags", "importance", "confidence_score",
    "verification_status", "evidence_chain", "access_count", "apply_count",
    "last_applied", "chunk_state", "content_hash",
]


def export(out_dir: str | Path, db: Path = DB) -> int:
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT {', '.join(FIELDS)} FROM memory_chunks ORDER BY chunk_type, id"
    ).fetchall()
    conn.close()
    target = out / "chunks.jsonl"
    with target.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")
    print(f"{target}: {len(rows)} chunks")
    return len(rows)


def import_(src: str | Path, db: Path = DB) -> int:
    src = Path(src).expanduser()
    conn = sqlite3.connect(db)
    n = 0
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            cols = [k for k in FIELDS if k in d]
            marks = ",".join("?" * len(cols))
            conn.execute(
                f"INSERT OR REPLACE INTO memory_chunks ({','.join(cols)}) VALUES ({marks})",
                [d[k] for k in cols])
            n += 1
    conn.commit()
    conn.close()
    print(f"imported {n} chunks from {src}")
    return n


def _selfcheck(tmp: Path | None = None) -> None:
    import tempfile
    d = Path(tmp or tempfile.mkdtemp())
    db = d / "t.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE memory_chunks (id TEXT PRIMARY KEY, content TEXT, summary TEXT, "
              "chunk_type TEXT, created_at TEXT, updated_at TEXT, info_class TEXT, project TEXT, "
              "source_session TEXT, tags TEXT, importance REAL, confidence_score REAL, "
              "verification_status TEXT, evidence_chain TEXT, access_count INT, apply_count INT, "
              "last_applied TEXT, chunk_state TEXT, content_hash TEXT)")
    c.execute("INSERT INTO memory_chunks (id, content, chunk_type) VALUES ('a', 'x', 'decision')")
    c.commit()
    c.close()
    assert export(d / "out", db) == 1
    assert json.loads((d / "out" / "chunks.jsonl").read_text())["id"] == "a"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--out", required=True)
    i = sub.add_parser("import"); i.add_argument("--src", required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.out)
    else:
        import_(a.src)
