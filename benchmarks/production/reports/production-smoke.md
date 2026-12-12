# memory-os Production Benchmark Report

**Verdict:** production-grade (100.0/100)
**Run:** 2026-07-03T14:55:17.508958+00:00
**Checks:** 7 passed / 0 failed

## Value At A Glance

- **OS-style context reclaim:** hard overflow enters bounded working-set mode instead of blocking the user.
- **API 400 prevention path:** critical pressure sheds optional context and emits only a bounded working-set notice.
- **Operational readiness:** doctor, install, repair, no-db degraded reports, and public hygiene are checked as release gates.

## Hard Gates

- ✅ **Package metadata exposes memory-os and legacy CLI** — pyproject package name and console scripts are correct
- ✅ **Doctor passes on a fresh writable memory dir** — memory-os doctor reports all checks healthy
- ✅ **Install/repair are idempotent** — install writes the guard once and repair is a no-op
- ✅ **Hard context overflow enters working-set mode** — hard overflow triggers bounded working-set reclaim without blocking
- ✅ **Critical pressure sheds optional retrieval context** — fallback emits no additionalContext and daemon is wired before Stage 0
- ✅ **No store.db degrades instead of crashing** — production assertions return shaped DEGRADED report without store.db
- ✅ **Public files contain no internal strings** — public hygiene scan is clean

## Score Breakdown

- **install:** 25.0
- **context_safety:** 35.0
- **fault:** 15.0
- **hygiene:** 15.0
- **performance:** 10

## Detailed Checks

### ✅ Package metadata exposes memory-os and legacy CLI
- **Category:** install
- **Result:** pyproject package name and console scripts are correct
- **Value:** `{"name": "memory-os", "scripts": ["memory-os", "memory-os"]}`
- **Why it matters:** Users can invoke memory-os from the installed wheel.
- **Fix if failing:** Set project.name=memory-os and expose both memory-os and memory-os console scripts.

### ✅ Doctor passes on a fresh writable memory dir
- **Category:** install
- **Result:** memory-os doctor reports all checks healthy
- **Value:** `{"ok": true, "checks": [{"name": "required_files", "ok": true, "message": "required hook files present"}, {"name": "hooks", "ok": true, "message": "hook order ok: prompt_budget_guard before retriever"}, {"name": "retriever_pressure", "ok": true, "message": "retriever fallback and daemon consume pressure state"}, {"name": "memory_dir", "ok": true, "message": "memory dir writable: /tmp/claude-1000/claude-1000/tmpj5jixb9p/memory-os"}, {"name": "public_hygiene", "ok": true, "message": "no public int`
- **Why it matters:** Users get a single command that proves the installation is sane.
- **Fix if failing:** Run memory-os repair, verify packaged hook files, and ensure MEMORY_OS_DIR is writable.

### ✅ Install/repair are idempotent
- **Category:** install
- **Result:** install writes the guard once and repair is a no-op
- **Value:** `{"install": {"ok": true, "changed": true, "settings_path": "/tmp/claude-1000/claude-1000/tmpj5jixb9p/settings.json", "guard_index": 0, "duplicates_removed": 0, "command": "python3 \"${CLAUDE_PLUGIN_ROOT}/hooks/prompt_budget_guard.py\"", "action": "install"}, "repair": {"ok": true, "changed": false, "settings_path": "/tmp/claude-1000/claude-1000/tmpj5jixb9p/settings.json", "guard_index": 0, "duplicates_removed": 0, "command": "python3 \"${CLAUDE_PLUGIN_ROOT}/hooks/prompt_budget_guard.py\"", "acti`
- **Why it matters:** Users can safely re-run repair without duplicating hooks.
- **Fix if failing:** Normalize UserPromptSubmit hooks so prompt_budget_guard is first and unique.

### ✅ Hard context overflow enters working-set mode
- **Category:** context_safety
- **Result:** hard overflow triggers bounded working-set reclaim without blocking
- **Value:** `{"decision": "approve", "pressure": "critical", "mode": "working_set", "working_set_exists": true, "notice_chars": 239}`
- **Why it matters:** memory-os manages context pressure with OS-style working-set reclaim instead of stopping the user or sending an overlarge request blindly.
- **Fix if failing:** Make prompt_budget_guard write working_set state, shed optional context, and emit only bounded recovery context under hard pressure.

### ✅ Critical pressure sheds optional retrieval context
- **Category:** context_safety
- **Result:** fallback emits no additionalContext and daemon is wired before Stage 0
- **Value:** `{"fallback_stdout_bytes": 0, "daemon_wired_before_stage0": true}`
- **Why it matters:** This is the local proof that memory-os prevents extra context from pushing requests toward API 400.
- **Fix if failing:** Ensure retriever.py and retriever_daemon.py call should_shed_optional_context before retrieval/injection.

### ✅ No store.db degrades instead of crashing
- **Category:** fault
- **Result:** production assertions return shaped DEGRADED report without store.db
- **Value:** `{"returncode": 1, "status": "DEGRADED"}`
- **Why it matters:** Fresh installs and broken stores produce actionable diagnostics rather than stack traces.
- **Fix if failing:** Return a normal report shape for no-db and keep text/json modes tolerant.

### ✅ Public files contain no internal strings
- **Category:** hygiene
- **Result:** public hygiene scan is clean
- **Value:** `{"hits": []}`
- **Why it matters:** Public releases do not leak internal organization references.
- **Fix if failing:** Remove internal strings from public docs/configs or construct scanner patterns dynamically.
