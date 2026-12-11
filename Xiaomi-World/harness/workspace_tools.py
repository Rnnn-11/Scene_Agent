"""Claude-Code-grade surgical file tools (`read_file`, `write_file`, `edit_file`, `list_files`) for Stirrup.

Eliminates brittle Bash heredoc quoting/escaping errors when Coding Agents author or patch large
Three.js `index.html` and ES module files inside a Stirrup `LocalCodeExecToolProvider` workspace.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from stirrup import Tool, ToolResult, ToolUseCountMetadata
from stirrup.tools.code_backends import LocalCodeExecToolProvider


def _safe_resolve(root: Path, rel_path: str) -> Path:
    candidate = (root / rel_path).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path '{rel_path}' escapes workspace root.")
    return candidate


class ReadFileParams(BaseModel):
    path: Annotated[str, Field(description="Relative path to file inside workspace (e.g. 'skills/xm-world-contract/SKILL.md' or 'index.html').")]
    start_line: Annotated[int, Field(default=1, description="1-based start line (inclusive).")]
    end_line: Annotated[int, Field(default=550, description="1-based end line (inclusive).")]


class WriteFileParams(BaseModel):
    path: Annotated[str, Field(description="Relative file path to create or overwrite (e.g. 'index.html').")]
    content: Annotated[str, Field(description="Complete UTF-8 text content to write.")]


class EditFileParams(BaseModel):
    path: Annotated[str, Field(description="Relative file path to edit (e.g. 'index.html').")]
    old_string: Annotated[str, Field(description="Exact existing text block to replace (including indentation).")]
    new_string: Annotated[str, Field(description="Replacement text block.")]


class ListFilesParams(BaseModel):
    directory: Annotated[str, Field(default=".", description="Relative directory inside workspace to list.")]


def make_workspace_file_tools(
    code_provider: LocalCodeExecToolProvider,
    on_file_modified: Callable[[str, str, Path], None] | None = None,
) -> list[Tool]:
    """Build workspace-scoped Read / Write / Edit / List tools bound to `code_provider.temp_dir`."""

    async def _read_file(params: ReadFileParams) -> ToolResult[ToolUseCountMetadata]:
        if code_provider.temp_dir is None:
            return ToolResult(content="ERROR: Workspace not initialized.", metadata=ToolUseCountMetadata(), success=False)
        try:
            fp = _safe_resolve(code_provider.temp_dir, params.path)
            if not fp.is_file():
                return ToolResult(content=f"ERROR: File not found: {params.path}", metadata=ToolUseCountMetadata(), success=False)
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, params.start_line)
            e = min(len(lines), max(s, params.end_line))
            numbered = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
            header = f"[{params.path} — showing lines {s}-{e} of {len(lines)}]\n"
            return ToolResult(content=header + numbered, metadata=ToolUseCountMetadata(), success=True)
        except Exception as exc:
            return ToolResult(content=f"ERROR: {exc}", metadata=ToolUseCountMetadata(), success=False)

    async def _write_file(params: WriteFileParams) -> ToolResult[ToolUseCountMetadata]:
        if code_provider.temp_dir is None:
            return ToolResult(content="ERROR: Workspace not initialized.", metadata=ToolUseCountMetadata(), success=False)
        try:
            fp = _safe_resolve(code_provider.temp_dir, params.path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(params.content, encoding="utf-8")
            if on_file_modified is not None:
                on_file_modified(params.path, "write", code_provider.temp_dir)
            line_cnt = params.content.count("\n") + 1
            return ToolResult(
                content=f"Wrote {len(params.content)} chars ({line_cnt} lines) to {params.path}.",
                metadata=ToolUseCountMetadata(),
                success=True,
            )
        except Exception as exc:
            return ToolResult(content=f"ERROR: {exc}", metadata=ToolUseCountMetadata(), success=False)

    async def _edit_file(params: EditFileParams) -> ToolResult[ToolUseCountMetadata]:
        if code_provider.temp_dir is None:
            return ToolResult(content="ERROR: Workspace not initialized.", metadata=ToolUseCountMetadata(), success=False)
        try:
            fp = _safe_resolve(code_provider.temp_dir, params.path)
            if not fp.is_file():
                return ToolResult(content=f"ERROR: File not found: {params.path}", metadata=ToolUseCountMetadata(), success=False)
            text = fp.read_text(encoding="utf-8")
            count = text.count(params.old_string)
            if count == 0:
                return ToolResult(
                    content=f"ERROR: `old_string` not found in {params.path}. Read the relevant lines first to match exact whitespace.",
                    metadata=ToolUseCountMetadata(),
                    success=False,
                )
            updated = text.replace(params.old_string, params.new_string, 1)
            fp.write_text(updated, encoding="utf-8")
            if on_file_modified is not None:
                on_file_modified(params.path, "edit", code_provider.temp_dir)
            return ToolResult(
                content=f"Updated {params.path} successfully (matched {count} occurrence(s), replaced first).",
                metadata=ToolUseCountMetadata(),
                success=True,
            )
        except Exception as exc:
            return ToolResult(content=f"ERROR: {exc}", metadata=ToolUseCountMetadata(), success=False)

    async def _list_files(params: ListFilesParams) -> ToolResult[ToolUseCountMetadata]:
        if code_provider.temp_dir is None:
            return ToolResult(content="ERROR: Workspace not initialized.", metadata=ToolUseCountMetadata(), success=False)
        try:
            dp = _safe_resolve(code_provider.temp_dir, params.directory)
            if not dp.is_dir():
                return ToolResult(content=f"ERROR: Directory not found: {params.directory}", metadata=ToolUseCountMetadata(), success=False)
            entries = sorted(
                f"{p.relative_to(code_provider.temp_dir)}{'/' if p.is_dir() else ''}"
                for p in dp.rglob("*")
                if not any(part.startswith(".") for part in p.relative_to(code_provider.temp_dir).parts)
            )
            return ToolResult(content="\n".join(entries[:200]) or "(empty)", metadata=ToolUseCountMetadata(), success=True)
        except Exception as exc:
            return ToolResult(content=f"ERROR: {exc}", metadata=ToolUseCountMetadata(), success=False)

    return [
        Tool(
            name="read_file",
            description="Read lines from a file in the workspace (prefer this over `cat` in shell).",
            parameters=ReadFileParams,
            executor=_read_file,
        ),
        Tool(
            name="write_file",
            description="Create or overwrite a file cleanly without shell quoting issues (prefer this for writing index.html).",
            parameters=WriteFileParams,
            executor=_write_file,
        ),
        Tool(
            name="edit_file",
            description="Surgically replace an exact string block in an existing file without rewriting the whole file.",
            parameters=EditFileParams,
            executor=_edit_file,
        ),
        Tool(
            name="list_files",
            description="List files and subdirectories in the workspace.",
            parameters=ListFilesParams,
            executor=_list_files,
        ),
    ]
