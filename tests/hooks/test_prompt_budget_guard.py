#!/usr/bin/env python3
"""prompt_budget_guard.py 的最小回归测试。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HOOKS_DIR = Path(__file__).resolve().parents[2] / "hooks"
SCRIPT = HOOKS_DIR / "prompt_budget_guard.py"
HOOKS_JSON = HOOKS_DIR / "hooks.json"


def run_guard(
    prompt: str,
    budget: int,
    heartbeat_dir: Path,
    transcript_path: Path | None = None,
    total_budget: int = 1000,
    warn_budget: int | None = None,
    static_reserve: int = 100,
    downstream_reserve: int | None = None,
    session_id: str | None = None,
    session_id_key: str = "session_id",
    cwd: Path | None = None,
    state_file: Path | None = None,
    compact_marker_scan_bytes: int | None = None,
    hard_reclaim_target_bytes: int | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MEMORY_OS_PROMPT_CHAR_BUDGET"] = str(budget)
    env["MEMORY_OS_TOTAL_CONTEXT_CHAR_BUDGET"] = str(total_budget)
    if warn_budget is not None:
        env["MEMORY_OS_TOTAL_CONTEXT_WARN_CHARS"] = str(warn_budget)
    else:
        env.pop("MEMORY_OS_TOTAL_CONTEXT_WARN_CHARS", None)
    env["MEMORY_OS_STATIC_CONTEXT_RESERVE_CHARS"] = str(static_reserve)
    env.pop("MEMORY_OS_DOWNSTREAM_CONTEXT_RESERVE_CHARS", None)
    if downstream_reserve is not None:
        env["MEMORY_OS_DOWNSTREAM_CONTEXT_RESERVE_CHARS"] = str(downstream_reserve)
    env.pop("MEMORY_OS_COMPACT_MARKER_SCAN_BYTES", None)
    if compact_marker_scan_bytes is not None:
        env["MEMORY_OS_COMPACT_MARKER_SCAN_BYTES"] = str(compact_marker_scan_bytes)
    env.pop("MEMORY_OS_HARD_TRANSCRIPT_RECLAIM_TARGET_BYTES", None)
    if hard_reclaim_target_bytes is not None:
        env["MEMORY_OS_HARD_TRANSCRIPT_RECLAIM_TARGET_BYTES"] = str(hard_reclaim_target_bytes)
    env["HARNESS_HEARTBEAT_DIR"] = str(heartbeat_dir)
    env["MEMORY_OS_DIR"] = str(heartbeat_dir / "memory-os")
    env["HOME"] = str(state_file.parent.parent.parent if state_file is not None else heartbeat_dir / "home")
    payload = {"prompt": prompt}
    if session_id is not None:
        payload[session_id_key] = session_id
    if cwd is not None:
        payload["cwd"] = str(cwd)
    if transcript_path is not None:
        payload["transcript_path"] = str(transcript_path)
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


def write_transcript(path: Path, text: str) -> None:
    path.write_text(
        json.dumps({"message": {"content": [{"type": "text", "text": text}]}}) + "\n",
        encoding="utf-8",
    )


def claude_project_slug(path: Path) -> str:
    return str(path.resolve()).replace("/", "-")


def write_compacted_transcript(path: Path, before: str, after: str) -> None:
    path.write_text(
        json.dumps({"message": {"content": [{"type": "text", "text": before}]}})
        + "\n"
        + json.dumps({"attachment": {"type": "hook_success", "hookEvent": "SessionStart", "hookName": "SessionStart:compact"}})
        + "\n"
        + json.dumps({"message": {"content": [{"type": "text", "text": after}]}})
        + "\n",
        encoding="utf-8",
    )


def write_stdout_compacted_transcript(path: Path, before: str, after: str) -> None:
    path.write_text(
        json.dumps({"message": {"content": [{"type": "text", "text": before}]}})
        + "\n"
        + json.dumps({
            "attachment": {
                "type": "hook_success",
                "hookName": "SessionStart:compact",
                "hookEvent": "SessionStart",
                "stdout": json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart:compact"}}),
            }
        })
        + "\n"
        + json.dumps({"message": {"content": [{"type": "text", "text": after}]}})
        + "\n",
        encoding="utf-8",
    )


def write_marker_transcript(path: Path, marker: str | dict[str, object]) -> None:
    marker_line = marker if isinstance(marker, str) else json.dumps(marker)
    path.write_text(
        json.dumps({"message": {"content": [{"type": "text", "text": "h" * 5000}]}})
        + "\n"
        + marker_line
        + "\n"
        + json.dumps({"message": {"content": [{"type": "text", "text": "fresh"}]}})
        + "\n",
        encoding="utf-8",
    )


def assert_prompt_budget_guard_wired_first() -> None:
    config = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
    user_prompt_submit = config["hooks"]["UserPromptSubmit"]
    commands = [
        hook.get("command", "")
        for entry in user_prompt_submit
        for hook in entry.get("hooks", [])
    ]
    guard_index = next(i for i, command in enumerate(commands) if "prompt_budget_guard.py" in command)
    retriever_index = next(i for i, command in enumerate(commands) if "retriever_wrapper.sh" in command)
    assert guard_index == 0
    assert guard_index < retriever_index
    guard_hook = user_prompt_submit[0]["hooks"][0]
    assert guard_hook["async"] is False
    assert guard_hook["timeout"] >= 10


def main() -> None:
    assert_prompt_budget_guard_wired_first()

    with tempfile.TemporaryDirectory() as tmp:
        heartbeat_dir = Path(tmp)
        transcript = heartbeat_dir / "transcript.jsonl"

        allowed = run_guard("hello", 10, heartbeat_dir, total_budget=50_000)
        assert allowed.returncode == 0, allowed.stdout + allowed.stderr
        heartbeat_path = heartbeat_dir / "prompt_budget_guard.last_run.json"
        if heartbeat_path.exists():
            heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
            assert heartbeat["explicit_ok"] is True
            assert "within budget" in heartbeat["summary"]

        oversized_prompt = run_guard("x" * 11, 10, heartbeat_dir, total_budget=50_000)
        assert oversized_prompt.returncode == 0, oversized_prompt.stdout + oversized_prompt.stderr
        payload = json.loads(oversized_prompt.stdout)
        assert payload["decision"] == "approve"
        assert "exceeds local budget" in payload["reason"]
        assert payload["detail"]["prompt_chars"] == 11
        if heartbeat_path.exists():
            heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
            assert heartbeat["explicit_ok"] is True
            assert "warn prompt" in heartbeat["summary"]
        pressure_state = json.loads((heartbeat_dir / "memory-os" / "context_pressure_state.json").read_text(encoding="utf-8"))
        assert pressure_state["last_pressure_level"] == "high"

        write_transcript(transcript, "t" * 950)
        fallback_home = heartbeat_dir / "fallback-home"
        fallback_cwd = heartbeat_dir / "workspace"
        fallback_cwd.mkdir(parents=True)
        fallback_session_id = "fallback-session"
        fallback_project_dir = fallback_home / ".claude" / "projects" / claude_project_slug(fallback_cwd)
        fallback_project_dir.mkdir(parents=True)
        fallback_transcript = fallback_project_dir / f"{fallback_session_id}.jsonl"
        write_transcript(fallback_transcript, "f" * 950)
        fallback_context = run_guard(
            "ok",
            10,
            heartbeat_dir / "fallback",
            total_budget=41_000,
            static_reserve=100,
            session_id=fallback_session_id,
            session_id_key="sessionId",
            cwd=fallback_cwd,
            state_file=fallback_home / ".claude" / "memory-os" / "state.json",
        )
        assert fallback_context.returncode == 0, fallback_context.stdout + fallback_context.stderr
        fallback_payload = json.loads(fallback_context.stdout)
        assert fallback_payload["detail"]["transcript_chars"] >= 950
        fallback_snapshot = json.loads((heartbeat_dir / "fallback" / "memory-os" / "context_rss_snapshot.json").read_text(encoding="utf-8"))
        assert fallback_snapshot["transcript_path"] == str(fallback_transcript)

        mismatched_context = run_guard(
            "ok",
            10,
            heartbeat_dir / "mismatched",
            total_budget=41_000,
            static_reserve=100,
            session_id="missing-session",
            session_id_key="sessionId",
            cwd=fallback_cwd,
            state_file=fallback_home / ".claude" / "memory-os" / "state.json",
        )
        assert mismatched_context.returncode == 0, mismatched_context.stdout + mismatched_context.stderr
        mismatched_payload = json.loads(mismatched_context.stdout) if mismatched_context.stdout else {}
        mismatched_snapshot = json.loads((heartbeat_dir / "mismatched" / "memory-os" / "context_rss_snapshot.json").read_text(encoding="utf-8"))
        assert mismatched_snapshot["transcript_path"] == ""
        assert mismatched_snapshot["transcript_chars"] == 0
        assert "projected request context" not in mismatched_payload.get("reason", "")

        oversized_context = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=transcript,
            total_budget=41_000,
            static_reserve=100,
        )
        assert oversized_context.returncode == 0, oversized_context.stdout + oversized_context.stderr
        payload = json.loads(oversized_context.stdout)
        assert payload["decision"] == "approve"
        assert "projected request context" in payload["reason"]
        assert "接管上下文治理" in payload["reason"] or "working-set" in payload["reason"]
        assert payload["detail"]["transcript_chars"] >= 950
        assert "hookSpecificOutput" in payload
        assert len(payload["hookSpecificOutput"]["additionalContext"]) <= 1200
        assert payload["detail"]["projected_context_chars"] >= 1052
        pressure_state = json.loads((heartbeat_dir / "memory-os" / "context_pressure_state.json").read_text(encoding="utf-8"))
        assert pressure_state["last_pressure_level"] == "critical"
        mode_state = json.loads((heartbeat_dir / "memory-os" / "context_mode_state.json").read_text(encoding="utf-8"))
        assert mode_state["mode"] == "working_set"
        working_set = heartbeat_dir / "memory-os" / "working_set" / "current.json"
        assert working_set.exists()
        rss_snapshot = json.loads((heartbeat_dir / "memory-os" / "context_rss_snapshot.json").read_text(encoding="utf-8"))
        assert rss_snapshot["projected_context_chars"] == payload["detail"]["projected_context_chars"]

        severe_context = run_guard(
            "trace_id: test-trace-400",
            100,
            heartbeat_dir,
            transcript_path=transcript,
            total_budget=900,
            static_reserve=100,
        )
        assert severe_context.returncode == 0, severe_context.stdout + severe_context.stderr
        severe_payload = json.loads(severe_context.stdout)
        assert severe_payload["decision"] == "approve"
        mode_state = json.loads((heartbeat_dir / "memory-os" / "context_mode_state.json").read_text(encoding="utf-8"))
        assert mode_state["mode"] == "emergency"
        oom_events = (heartbeat_dir / "memory-os" / "context_oom_events.jsonl").read_text(encoding="utf-8")
        assert "test-trace-400" in oom_events
        assert len(severe_payload["hookSpecificOutput"]["additionalContext"]) <= 700

        compact_recovery = run_guard(
            "/compact",
            1,
            heartbeat_dir,
            total_budget=50_000,
            static_reserve=100,
        )
        assert compact_recovery.returncode == 0, compact_recovery.stdout + compact_recovery.stderr
        mode_state = json.loads((heartbeat_dir / "memory-os" / "context_mode_state.json").read_text(encoding="utf-8"))
        assert mode_state["mode"] == "normal"
        pressure_state = json.loads((heartbeat_dir / "memory-os" / "context_pressure_state.json").read_text(encoding="utf-8"))
        assert pressure_state["last_pressure_level"] == "low"

        recovered = run_guard(
            "small prompt",
            100,
            heartbeat_dir,
            total_budget=50_000,
            static_reserve=100,
        )
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        mode_state = json.loads((heartbeat_dir / "memory-os" / "context_mode_state.json").read_text(encoding="utf-8"))
        assert mode_state["mode"] == "normal"
        pressure_state = json.loads((heartbeat_dir / "memory-os" / "context_pressure_state.json").read_text(encoding="utf-8"))
        assert pressure_state["last_pressure_level"] == "low"

        trace_only_dir = heartbeat_dir / "trace-only"
        trace_only = run_guard(
            "分析 trace_id: harmless-log-id 的普通日志",
            100,
            trace_only_dir,
            total_budget=50_000,
            static_reserve=100,
        )
        assert trace_only.returncode == 0, trace_only.stdout + trace_only.stderr
        assert not (trace_only_dir / "memory-os" / "context_oom_events.jsonl").exists()
        trace_only_mode = json.loads((trace_only_dir / "memory-os" / "context_mode_state.json").read_text(encoding="utf-8"))
        assert trace_only_mode["mode"] == "normal"

        slash_context_allowed = run_guard(
            "/clear",
            1,
            heartbeat_dir,
            transcript_path=transcript,
            total_budget=41_000,
            static_reserve=100,
        )
        assert slash_context_allowed.returncode == 0, slash_context_allowed.stdout + slash_context_allowed.stderr

        wrapped_slash_context_allowed = run_guard(
            "<command-name>/clear</command-name>",
            1,
            heartbeat_dir,
            transcript_path=transcript,
            total_budget=41_000,
            static_reserve=100,
        )
        assert wrapped_slash_context_allowed.returncode == 0, (
            wrapped_slash_context_allowed.stdout + wrapped_slash_context_allowed.stderr
        )

        wrapped_local_command_allowed = run_guard(
            "<command-name>/help</command-name>",
            1,
            heartbeat_dir,
            transcript_path=transcript,
            total_budget=41_000,
            static_reserve=100,
        )
        assert wrapped_local_command_allowed.returncode == 0, (
            wrapped_local_command_allowed.stdout + wrapped_local_command_allowed.stderr
        )

        downstream_warned = run_guard(
            "ok",
            10,
            heartbeat_dir,
            total_budget=1000,
            warn_budget=100,
            static_reserve=80,
            downstream_reserve=30,
        )
        assert downstream_warned.returncode == 0, downstream_warned.stdout + downstream_warned.stderr
        payload = json.loads(downstream_warned.stdout)
        assert payload["decision"] == "approve"
        assert payload["detail"]["downstream_context_reserve_chars"] == 30
        assert "downstream_reserve=30" in payload["reason"]
        pressure_state = json.loads((heartbeat_dir / "memory-os" / "context_pressure_state.json").read_text(encoding="utf-8"))
        assert pressure_state["last_pressure_level"] == "high"

        output_state_dir = heartbeat_dir / "output-state"
        output_memory_dir = output_state_dir / "memory-os"
        output_memory_dir.mkdir(parents=True)
        output_memory_state = output_memory_dir / "output_working_set_state.json"
        output_memory_state.write_text(
            json.dumps({
                "evidence_path": "/tmp/output-page.txt",
                "manifest_path": "/tmp/output-page.json",
                "pages": 3,
                "chars": 130000,
                "incomplete": True,
            }),
            encoding="utf-8",
        )
        output_notice_warned = run_guard(
            "ok",
            10,
            output_state_dir,
            total_budget=1000,
            warn_budget=100,
            static_reserve=80,
            downstream_reserve=30,
        )
        assert output_notice_warned.returncode == 0, output_notice_warned.stdout + output_notice_warned.stderr
        payload = json.loads(output_notice_warned.stdout)
        additional = payload["hookSpecificOutput"]["additionalContext"]
        assert "output_working_set" in additional
        assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" in additional
        assert "不要把调大 CLAUDE_CODE_MAX_OUTPUT_TOKENS 当默认" in additional
        assert "设置 CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in additional
        assert "提高 CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in additional

        output_normal_notice_dir = heartbeat_dir / "output-normal-notice"
        output_normal_memory_dir = output_normal_notice_dir / "memory-os"
        output_normal_memory_dir.mkdir(parents=True)
        (output_normal_memory_dir / "output_working_set_state.json").write_text(
            json.dumps({
                "evidence_path": "/tmp/output-page.txt",
                "manifest_path": "/tmp/output-page.json",
                "pages": 2,
                "chars": 90000,
                "incomplete": False,
            }),
            encoding="utf-8",
        )
        output_normal_notice = run_guard(
            "ok",
            10,
            output_normal_notice_dir,
            total_budget=50_000,
            static_reserve=80,
            downstream_reserve=30,
        )
        assert output_normal_notice.returncode == 0, output_normal_notice.stdout + output_normal_notice.stderr
        payload = json.loads(output_normal_notice.stdout)
        assert payload["decision"] == "approve"
        assert "output_working_set" in payload["hookSpecificOutput"]["additionalContext"]

        reported_400_transcript = heartbeat_dir / "reported-400.jsonl"
        reported_400_transcript.write_text(
            "".join(
                json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "r" * 4096}}) + "\n"
                for _ in range(120)
            ),
            encoding="utf-8",
        )
        reported_400 = run_guard(
            "API Error: 400 Your input exceeds the context window of this model. trace_id: reported-400-trace",
            500,
            heartbeat_dir / "reported-400-state",
            transcript_path=reported_400_transcript,
            total_budget=900_000,
            warn_budget=800_000,
            static_reserve=100,
            downstream_reserve=1,
        )
        assert reported_400.returncode == 0, reported_400.stdout + reported_400.stderr
        payload = json.loads(reported_400.stdout)
        assert payload["decision"] == "approve"
        assert payload["hard_transcript_reclaim"]["changed"] is True
        assert "reported-400-trace" in (heartbeat_dir / "reported-400-state" / "memory-os" / "context_oom_events.jsonl").read_text(encoding="utf-8")

        raw_transcript = heartbeat_dir / "raw-transcript.jsonl"
        raw_transcript.write_text("not-json\n" + ("z" * 300), encoding="utf-8")
        raw_warned = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=raw_transcript,
            total_budget=1000,
            warn_budget=350,
            static_reserve=100,
            downstream_reserve=1,
        )
        assert raw_warned.returncode == 0, raw_warned.stdout + raw_warned.stderr
        payload = json.loads(raw_warned.stdout)
        assert payload["decision"] == "approve"
        assert payload["detail"]["transcript_chars"] >= 300

        metadata_heavy = heartbeat_dir / "metadata-heavy.jsonl"
        metadata_heavy.write_text(
            json.dumps({"message": {"content": [{"type": "text", "text": "tiny"}]}})
            + "\n"
            + json.dumps({"type": "attachment", "attachment": {"payload": "m" * 5000}})
            + "\n",
            encoding="utf-8",
        )
        metadata_warned = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=metadata_heavy,
            total_budget=10_000,
            warn_budget=5_000,
            static_reserve=100,
            downstream_reserve=1,
        )
        assert metadata_warned.returncode == 0, metadata_warned.stdout + metadata_warned.stderr
        payload = json.loads(metadata_warned.stdout)
        assert payload["decision"] == "approve"
        assert payload["detail"]["transcript_chars"] >= 5000

        home = heartbeat_dir / "home"
        memory_os = home / ".claude" / "memory-os"
        memory_os.mkdir(parents=True)
        state_file = memory_os / "thrashing_state.json"
        state_file.write_text(
            json.dumps({
                "schema_version": 2,
                "session_id": "session-after-compact",
                "epoch_id": 1,
                "last_compact_ts": 1,
                "session_bytes": 100,
                "epoch_bytes": 100,
            }),
            encoding="utf-8",
        )
        huge_historical_transcript = heartbeat_dir / "huge-historical.jsonl"
        write_compacted_transcript(huge_historical_transcript, "h" * 5000, "fresh")
        compact_allowed = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=huge_historical_transcript,
            total_budget=350,
            static_reserve=100,
            downstream_reserve=1,
            session_id="session-after-compact",
            state_file=state_file,
        )
        assert compact_allowed.returncode == 0, compact_allowed.stdout + compact_allowed.stderr

        mismatched_session_allowed = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=huge_historical_transcript,
            total_budget=350,
            static_reserve=100,
            downstream_reserve=1,
            session_id="different-session",
            state_file=state_file,
        )
        assert mismatched_session_allowed.returncode == 0, mismatched_session_allowed.stdout + mismatched_session_allowed.stderr

        stale_epoch_transcript = heartbeat_dir / "stale-epoch.jsonl"
        write_compacted_transcript(stale_epoch_transcript, "h" * 5000, "a" * 500)
        stale_epoch_warned = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=stale_epoch_transcript,
            total_budget=350,
            static_reserve=100,
            downstream_reserve=1,
            session_id="session-after-compact",
            state_file=state_file,
        )
        assert stale_epoch_warned.returncode == 0, stale_epoch_warned.stdout + stale_epoch_warned.stderr
        payload = json.loads(stale_epoch_warned.stdout)
        assert payload["decision"] == "approve"
        assert payload["detail"]["transcript_accounting"] == "compact_epoch"
        assert payload["detail"]["transcript_chars"] >= 500

        stdout_marker_transcript = heartbeat_dir / "stdout-marker.jsonl"
        write_stdout_compacted_transcript(stdout_marker_transcript, "h" * 5000, "fresh")
        stdout_marker_allowed = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=stdout_marker_transcript,
            total_budget=500,
            static_reserve=100,
            downstream_reserve=1,
            session_id="different-session",
            state_file=state_file,
        )
        assert stdout_marker_allowed.returncode == 0, stdout_marker_allowed.stdout + stdout_marker_allowed.stderr

        marker_shapes: list[str | dict[str, Any]] = [
            {"hook_event_name": "PostCompact"},
            {"hookSpecificOutput": {"hookEventName": "PostCompact"}},
            {"attachment": {"stdout": json.dumps({"hookSpecificOutput": {"hookEventName": "PostCompact"}})}},
            '{"subtype": "compact"}',
        ]
        for index, marker in enumerate(marker_shapes):
            marker_transcript = heartbeat_dir / f"marker-shape-{index}.jsonl"
            write_marker_transcript(marker_transcript, marker)
            marker_allowed = run_guard(
                "ok",
                10,
                heartbeat_dir,
                transcript_path=marker_transcript,
                total_budget=350,
                static_reserve=100,
                downstream_reserve=1,
                session_id="different-session",
                state_file=state_file,
            )
            assert marker_allowed.returncode == 0, marker_allowed.stdout + marker_allowed.stderr

        early_marker_transcript = heartbeat_dir / "early-marker.jsonl"
        write_compacted_transcript(early_marker_transcript, "h" * 5000, "fresh")
        with early_marker_transcript.open("a", encoding="utf-8") as transcript_file:
            transcript_file.write("not-json\n" + ("z" * 4_100_000))
        early_marker_warned = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=early_marker_transcript,
            total_budget=350,
            static_reserve=100,
            downstream_reserve=1,
            session_id="different-session",
            state_file=state_file,
        )
        assert early_marker_warned.returncode == 0, early_marker_warned.stdout + early_marker_warned.stderr
        payload = json.loads(early_marker_warned.stdout)
        assert payload["decision"] == "approve"
        assert payload["hard_transcript_reclaim"]["changed"] is True
        assert payload["detail"]["transcript_chars"] < 4_000_000

        bounded_scan_transcript = heartbeat_dir / "bounded-scan.jsonl"
        write_compacted_transcript(bounded_scan_transcript, "h" * 5000, "fresh")
        bounded_scan_allowed = run_guard(
            "ok",
            10,
            heartbeat_dir,
            transcript_path=bounded_scan_transcript,
            total_budget=10_000,
            static_reserve=100,
            downstream_reserve=1,
            session_id="different-session",
            state_file=state_file,
            compact_marker_scan_bytes=64,
        )
        assert bounded_scan_allowed.returncode == 0, bounded_scan_allowed.stdout + bounded_scan_allowed.stderr
        assert bounded_scan_allowed.stdout == ""

        hard_reclaim_transcript = heartbeat_dir / "hard-reclaim.jsonl"
        hard_reclaim_transcript.write_text(
            "".join(
                json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "x" * 4096}}) + "\n"
                for _ in range(180)
            ),
            encoding="utf-8",
        )
        hard_reclaimed = run_guard(
            "ok",
            10,
            heartbeat_dir / "hard-reclaim-state",
            transcript_path=hard_reclaim_transcript,
            total_budget=200_000,
            warn_budget=20_000,
            static_reserve=100,
            downstream_reserve=1,
            hard_reclaim_target_bytes=120_000,
        )
        assert hard_reclaimed.returncode == 0, hard_reclaimed.stdout + hard_reclaimed.stderr
        payload = json.loads(hard_reclaimed.stdout)
        assert payload["decision"] == "approve"
        assert payload["hard_transcript_reclaim"]["changed"] is True
        assert payload["hard_transcript_reclaim"]["target_bytes"] == 120_000
        assert hard_reclaim_transcript.stat().st_size < payload["hard_transcript_reclaim"]["original_bytes"]
        assert "memory-os-reclaim-header" in hard_reclaim_transcript.read_text(encoding="utf-8")

        default_target_transcript = heartbeat_dir / "default-target-hard-reclaim.jsonl"
        default_target_transcript.write_text(
            "".join(
                json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "z" * 4096}}) + "\n"
                for _ in range(180)
            ),
            encoding="utf-8",
        )
        default_target_reclaimed = run_guard(
            "ok",
            10,
            heartbeat_dir / "default-target-hard-reclaim-state",
            transcript_path=default_target_transcript,
            total_budget=200_000,
            warn_budget=20_000,
            static_reserve=100,
            downstream_reserve=1,
        )
        assert default_target_reclaimed.returncode == 0, default_target_reclaimed.stdout + default_target_reclaimed.stderr
        payload = json.loads(default_target_reclaimed.stdout)
        assert payload["hard_transcript_reclaim"]["changed"] is True
        assert payload["hard_transcript_reclaim"]["target_bytes"] <= 200_000
        assert payload["detail"]["projected_context_chars"] <= payload["detail"]["total_context_hard_chars"]

    print("✅ prompt_budget_guard tests passed")


def test_prompt_budget_guard_regression() -> None:
    main()


if __name__ == "__main__":
    main()
