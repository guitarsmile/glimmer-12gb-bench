"""Cell C2: Hermetic `bwrap` Agentic Coding Benchmark with isolated post-run hidden-oracle evaluation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.runtimes import RunningServer, chat_completion_instrumented
from bench.telemetry import TelemetrySampler
from fixtures.agentic.tasks import AGENTIC_TASKS

AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the UTF-8 contents of a file inside the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in the workspace."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite an editable source file inside the task workspace with complete updated Python code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative source file path to write."},
                    "content": {"type": "string", "description": "Complete UTF-8 file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pytest",
            "description": "Run pytest on test_visible.py inside an isolated networkless sandbox and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


def _resolve_safe_workspace_file(ws: Path, rel: str, *, allow_Set: set[str] | None = None) -> Path:
    """Resolves a single-segment relative file inside `ws`, rejecting symlinks, traversal, and unlisted writes."""
    clean_rel = str(rel).strip().removeprefix("./")
    if not clean_rel or "/" in clean_rel or "\\" in clean_rel or ".." in clean_rel:
        raise ValueError(f"Only top-level workspace filenames are permitted, got '{rel}'")
    if allow_Set is not None and clean_rel not in allow_Set:
        raise PermissionError(f"Writing '{clean_rel}' is forbidden; editable files: {sorted(allow_Set)}")
    ws_real = ws.resolve()
    raw_target = ws_real / clean_rel
    if raw_target.is_symlink():
        raise PermissionError(f"Symlink access forbidden: '{clean_rel}'")
    resolved = raw_target.resolve()
    if resolved.parent != ws_real:
        raise ValueError(f"Path '{rel}' escapes workspace")
    return resolved


def build_hermetic_bwrap_pytest_cmd(ws: Path, test_filename: str) -> list[str]:
    """Constructs a minimal-root `bwrap --unshare-all --clearenv` command hiding `/home`, `/mnt`, `/root`, and `/var`."""
    ws_real = str(ws.resolve())
    cmd: list[str] = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
    ]
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
        if Path(sys_dir).exists():
            cmd.extend(["--ro-bind", sys_dir, sys_dir])
    cmd.extend(
        [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            ws_real,
            "/workspace",
            "--chdir",
            "/workspace",
            "--",
            "python3",
            "-I",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            test_filename,
        ]
    )
    return cmd


def _run_pytest_in_bwrap(ws: Path, test_filename: str, timeout_s: float = 20.0) -> tuple[bool, str]:
    """Executes `python3 -I -m pytest` inside a hermetic minimal-filesystem `bwrap --unshare-all` sandbox."""
    cmd = build_hermetic_bwrap_pytest_cmd(ws, test_filename)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        out = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, out[-2500:]
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout_s}s"


def parse_fallback_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parses `<atem:function_calls>` or `<tool_call>` blocks if emitted inside raw content."""
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(
        re.finditer(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', text, flags=re.DOTALL)
    ):
        fn_name = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(
            r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', body, flags=re.DOTALL
        ):
            args[pm.group(1).strip()] = pm.group(2)
        calls.append(
            {
                "id": f"fallback_atem_{idx}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args)},
            }
        )
    if calls:
        return calls

    for idx, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)):
        try:
            obj = json.loads(m.group(1))
            if "name" in obj:
                calls.append(
                    {
                        "id": f"fallback_tc_{idx}",
                        "type": "function",
                        "function": {
                            "name": str(obj["name"]),
                            "arguments": json.dumps(obj.get("arguments") or {}),
                        },
                    }
                )
        except json.JSONDecodeError:
            continue
    return calls


def sanitize_tool_call_for_history(
    tc: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Parses tool-call arguments and normalizes malformed/truncated JSON so OpenAI/Jinja servers never HTTP 500."""
    fn = tc.get("function") or {}
    fn_name = str(fn.get("name", ""))
    raw_args = fn.get("arguments", "")
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for tool arguments, got {type(parsed).__name__}")
        safe_tc = {
            "id": tc.get("id") or "call_0",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": raw_args if isinstance(raw_args, str) and raw_args.strip() else json.dumps(parsed),
            },
        }
        return safe_tc, parsed, None
    except Exception as exc:
        safe_tc = {
            "id": tc.get("id") or "call_0",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps({"_malformed_or_truncated_arguments": str(raw_args)[:500]}),
            },
        }
        return safe_tc, None, f"ERROR: invalid JSON tool arguments (likely truncated or malformed): {exc}"


def evaluate_candidate_hermetically(
    task: dict[str, Any],
    candidate_files: dict[str, str],
) -> tuple[bool, str, bool, str]:
    """Runs visible and hidden oracle suites in a fresh uncontaminated temp workspace never touched by the agent."""
    with tempfile.TemporaryDirectory(prefix=f"glimmer_eval_{task['task_id']}_") as eval_tmp:
        eval_ws = Path(eval_tmp)
        for fname in task["editable_files"]:
            (eval_ws / fname).write_text(candidate_files[fname], encoding="utf-8")
        (eval_ws / "test_visible.py").write_text(task["buggy_files"]["test_visible.py"], encoding="utf-8")
        vis_ok, vis_log = _run_pytest_in_bwrap(eval_ws, "test_visible.py")

        (eval_ws / "test_hidden_oracle.py").write_text(task["hidden_oracle_test"], encoding="utf-8")
        oracle_ok, oracle_log = _run_pytest_in_bwrap(eval_ws, "test_hidden_oracle.py")
        return vis_ok, vis_log, oracle_ok, oracle_log


def run_single_agentic_task(
    server: RunningServer,
    task: dict[str, Any],
    *,
    code_sha256: str,
    window_preflight_ok: bool,
    max_turns: int = 8,
    max_tokens_per_turn: int = 4096,
) -> dict[str, Any]:
    editable_set = set(task["editable_files"])
    readable_set = set(task["buggy_files"].keys())

    with tempfile.TemporaryDirectory(prefix=f"glimmer_agent_{task['task_id']}_") as tmp_str:
        ws = Path(tmp_str)
        for fname, fcontent in task["buggy_files"].items():
            (ws / fname).write_text(fcontent, encoding="utf-8")

        file_listing = ", ".join(sorted(task["buggy_files"].keys()))
        editable_listing = ", ".join(sorted(editable_set))
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous software engineering agent operating in an isolated offline workspace. "
                    "Inspect files with `read_file`, write complete fixed code to the editable implementation file with `write_file`, "
                    "and verify with `run_pytest` before giving a brief final summary. Never modify `test_visible.py`."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Workspace files: {file_listing} (editable: {editable_listing})\n\n"
                    f"Task:\n{task['prompt']}"
                ),
            },
        ]

        started_utc = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        sampler = TelemetrySampler(interval_s=0.25, server_pid=server.pid)
        sampler.start()

        turns_used = 0
        native_tool_calls = 0
        fallback_tool_calls = 0
        tool_errors = 0
        prompt_tok_sum = 0
        comp_tok_sum = 0
        reas_tok_sum = 0
        ans_tok_sum = 0
        turn_traces: list[dict[str, Any]] = []

        try:
            for turn_idx in range(1, max_turns + 1):
                turns_used = turn_idx
                res = chat_completion_instrumented(
                    server,
                    messages,
                    max_tokens=max_tokens_per_turn,
                    temperature=0.0,
                    tools=AGENT_TOOLS_SCHEMA,
                    timeout_s=360.0,
                )
                prompt_tok_sum += res["prompt_tokens"]
                comp_tok_sum += res["completion_tokens"]
                reas_tok_sum += res["reasoning_tokens"]
                ans_tok_sum += res["answer_tokens"]

                tcalls = list(res["tool_calls"])
                used_fallback = False
                if tcalls:
                    native_tool_calls += len(tcalls)
                else:
                    fb = parse_fallback_tool_calls(res["content"])
                    if fb:
                        tcalls = fb
                        fallback_tool_calls += len(fb)
                        used_fallback = True

                turn_traces.append(
                    {
                        "turn": turn_idx,
                        "ttft_s": res["ttft_s"],
                        "total_wall_s": res["total_wall_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "reasoning_tokens": res["reasoning_tokens"],
                        "reasoning_token_source": res["reasoning_token_source"],
                        "answer_tokens": res["answer_tokens"],
                        "finish_reason": res["finish_reason"],
                        "tool_calls": [tc["function"]["name"] for tc in tcalls],
                        "used_fallback_parser": used_fallback,
                    }
                )

                if not tcalls:
                    break

                safe_history_tcalls: list[dict[str, Any]] = []
                pending_tool_msgs: list[dict[str, Any]] = []

                for tc in tcalls:
                    safe_tc, parsed_args, parse_err = sanitize_tool_call_for_history(tc)
                    safe_history_tcalls.append(safe_tc)
                    fn_name = safe_tc["function"]["name"]

                    if parse_err is not None or parsed_args is None:
                        tool_errors += 1
                        tool_out = parse_err or "ERROR: invalid JSON tool arguments"
                    else:
                        try:
                            if fn_name == "read_file":
                                p = _resolve_safe_workspace_file(
                                    ws, str(parsed_args.get("path", "")), allow_Set=readable_set
                                )
                                tool_out = p.read_text(encoding="utf-8")
                            elif fn_name == "write_file":
                                rel = str(parsed_args.get("path", ""))
                                p = _resolve_safe_workspace_file(ws, rel, allow_Set=editable_set)
                                content_str = str(parsed_args.get("content", ""))
                                p.write_text(content_str, encoding="utf-8")
                                tool_out = f"OK: wrote {len(content_str.encode('utf-8'))} bytes to {p.name}"
                            elif fn_name == "run_pytest":
                                # Always restore clean test_visible.py before running in hermetic bwrap
                                (ws / "test_visible.py").write_text(
                                    task["buggy_files"]["test_visible.py"], encoding="utf-8"
                                )
                                ok_vis, py_out = _run_pytest_in_bwrap(ws, "test_visible.py")
                                tool_out = f"exit_ok={ok_vis}\n{py_out}"
                            else:
                                tool_errors += 1
                                tool_out = f"ERROR: unknown tool '{fn_name}'"
                        except Exception as exc:
                            tool_errors += 1
                            tool_out = f"ERROR: {exc}"

                    pending_tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": safe_tc["id"],
                            "content": tool_out,
                        }
                    )

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": res["content"] if not res["tool_calls"] else (res["content"] or ""),
                    "tool_calls": safe_history_tcalls,
                }
                messages.append(assistant_msg)
                messages.extend(pending_tool_msgs)
        finally:
            hw = sampler.stop()

        agent_loop_wall_s = round(time.perf_counter() - t0, 3)

        # Snapshot candidate implementation files for isolated evaluation & permanent auditability
        final_candidate_files: dict[str, str] = {}
        final_candidate_sha256: dict[str, str] = {}
        for fname in task["editable_files"]:
            p = _resolve_safe_workspace_file(ws, fname, allow_Set=editable_set)
            code_txt = p.read_text(encoding="utf-8")
            final_candidate_files[fname] = code_txt
            final_candidate_sha256[fname] = hashlib.sha256(code_txt.encode("utf-8")).hexdigest()

        t_ver = time.perf_counter()
        vis_ok, vis_log, oracle_ok, oracle_log = evaluate_candidate_hermetically(task, final_candidate_files)
        verification_wall_s = round(time.perf_counter() - t_ver, 3)
        total_task_wall_s = round(agent_loop_wall_s + verification_wall_s, 3)
        completed_utc = datetime.now(timezone.utc).isoformat()

        return {
            "run_id": str(uuid.uuid4()),
            "code_sha256": code_sha256,
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "target_id": server.target.target_id,
            "task_id": task["task_id"],
            "visible_passed": vis_ok,
            "oracle_passed": oracle_ok,
            "full_pass": bool(vis_ok and oracle_ok),
            "agent_loop_wall_s": agent_loop_wall_s,
            "verification_wall_s": verification_wall_s,
            "total_task_wall_s": total_task_wall_s,
            "wall_clock_s": agent_loop_wall_s,
            "turns_used": turns_used,
            "native_tool_calls": native_tool_calls,
            "fallback_tool_calls": fallback_tool_calls,
            "total_tool_calls": native_tool_calls + fallback_tool_calls,
            "tool_errors": tool_errors,
            "prompt_tokens_total": prompt_tok_sum,
            "completion_tokens_total": comp_tok_sum,
            "reasoning_tokens_total": reas_tok_sum,
            "answer_tokens_total": ans_tok_sum,
            "turn_traces": turn_traces,
            "final_candidate_files": final_candidate_files,
            "final_candidate_sha256": final_candidate_sha256,
            "visible_pytest_tail": vis_log[-1000:],
            "oracle_pytest_tail": oracle_log[-1000:],
            "server_placement": server.extra_meta,
            "window_preflight_ok": window_preflight_ok,
            "telemetry": hw,
        }


def run_agentic_suite_for_target(
    target_id: str,
    server: RunningServer,
    reasoning_effort: str,
    *,
    code_sha256: str,
    window_preflight_ok: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for task in AGENTIC_TASKS:
        rec = run_single_agentic_task(
            server,
            task,
            code_sha256=code_sha256,
            window_preflight_ok=window_preflight_ok,
        )
        rec["reasoning_effort"] = reasoning_effort
        results.append(rec)
    return results
