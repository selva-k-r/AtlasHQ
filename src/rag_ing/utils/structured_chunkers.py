"""Chunk sources along their own structure instead of a fixed character count.

- Markdown and docs pages: split on headings and keep the heading path
  (for example ``Quality measures > Definitions``) on every chunk.
- Python: the built-in ``ast`` module gives one chunk per top-level function or
  class (methods stay with their class unless the class is too large).
- SQL: ``sqlglot`` parses each statement; the whole statement is one chunk and
  each CTE becomes a small child chunk that points to its parent.
- YAML (dbt): each model's description and columns become one chunk tagged with
  the model name, so it can be joined to the model's SQL chunk.

Every function returns plain dicts ``{"content", "metadata"}`` so it can be used
with or without LangChain.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def chunk_id(source: str, *parts: Any) -> str:
    """Stable chunk id: same source and position give the same id across runs."""
    raw = "|".join([source, *[str(p) for p in parts]])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _split_long(text: str, max_chars: int) -> List[str]:
    """Split a too-long section on blank lines, then lines, never mid-line."""
    if len(text) <= max_chars:
        return [text]
    pieces, current = [], ""
    for block in re.split(r"(\n\s*\n)", text):
        if len(current) + len(block) > max_chars and current.strip():
            pieces.append(current)
            current = ""
        if len(block) > max_chars:
            for line in block.splitlines(keepends=True):
                if len(current) + len(line) > max_chars and current.strip():
                    pieces.append(current)
                    current = ""
                current += line
        else:
            current += block
    if current.strip():
        pieces.append(current)
    return pieces


def chunk_markdown(text: str, metadata: Dict[str, Any], max_chars: int = 3000) -> List[Dict[str, Any]]:
    """Split on headings; each chunk carries ``heading_path`` and ``section_title``."""
    source = str(metadata.get("source", ""))
    sections: List[Dict[str, Any]] = []
    path: List[str] = []
    current_lines: List[str] = []
    current_path: List[str] = []
    in_fence = False

    def flush():
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"path": list(current_path), "body": body})

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            current_path = list(path)
            current_lines = [line]
        else:
            current_lines.append(line)
    flush()

    chunks = []
    for s_idx, section in enumerate(sections):
        heading_path = " > ".join(section["path"])
        for p_idx, piece in enumerate(_split_long(section["body"], max_chars)):
            chunks.append({
                "content": piece,
                "metadata": {
                    **metadata,
                    "heading_path": heading_path,
                    "section_title": section["path"][-1] if section["path"] else "",
                    "chunk_method": "markdown_headings",
                    "chunk_index": len(chunks),
                    "chunk_id": chunk_id(source, "md", s_idx, p_idx),
                },
            })
    return chunks


def chunk_python(code: str, metadata: Dict[str, Any], max_chars: int = 4000) -> List[Dict[str, Any]]:
    """One chunk per top-level function or class; large classes split per method."""
    source = str(metadata.get("source", ""))
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        logger.debug(f"Python parse failed for {source}: {exc}")
        return []
    lines = code.splitlines(keepends=True)
    chunks: List[Dict[str, Any]] = []

    def add(node: ast.AST, kind: str, name: str, parent: Optional[str] = None):
        start = getattr(node, "lineno", 1)
        if getattr(node, "decorator_list", None):
            start = min(d.lineno for d in node.decorator_list)
        end = getattr(node, "end_lineno", start)
        body = "".join(lines[start - 1:end])
        chunks.append({
            "content": body,
            "metadata": {
                **metadata,
                "language": "python",
                "code_kind": kind,
                "symbol": f"{parent}.{name}" if parent else name,
                "parent_symbol": parent or "",
                "docstring": (ast.get_docstring(node) or "")[:500],
                "start_line": start,
                "end_line": end,
                "chunk_method": "python_ast",
                "chunk_id": chunk_id(source, "py", parent or "", name, start),
            },
        })

    module_lines: List[int] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, "function", node.name)
        elif isinstance(node, ast.ClassDef):
            size = len("".join(lines[node.lineno - 1:node.end_lineno]))
            if size <= max_chars:
                add(node, "class", node.name)
            else:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        add(child, "method", child.name, parent=node.name)
        else:
            module_lines.extend(range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1))

    if module_lines:  # imports, constants and module docstring
        body = "".join(lines[i - 1] for i in sorted(set(module_lines)))
        if body.strip():
            chunks.insert(0, {
                "content": body,
                "metadata": {**metadata, "language": "python", "code_kind": "module", "symbol": "<module>",
                             "parent_symbol": "", "docstring": (ast.get_docstring(tree) or "")[:500],
                             "start_line": min(module_lines), "end_line": max(module_lines),
                             "chunk_method": "python_ast", "chunk_id": chunk_id(source, "py", "<module>")},
            })
    if not chunks and code.strip():  # a short script with no functions
        chunks.append({"content": code, "metadata": {**metadata, "language": "python", "code_kind": "script",
                                                      "symbol": "<script>", "chunk_method": "python_ast",
                                                      "start_line": 1, "end_line": len(lines),
                                                      "chunk_id": chunk_id(source, "py", "<script>")}})
    return chunks


def sql_tables(sql: str, dialect: Optional[str] = None) -> Dict[str, Any]:
    """Tables read and CTE names in one SQL statement, using sqlglot when available."""
    try:
        import sqlglot
        from sqlglot import exp
    except ImportError:
        return {"tables": [], "ctes": []}
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return {"tables": [], "ctes": []}
    ctes = [c.alias_or_name for c in tree.find_all(exp.CTE)]
    tables = sorted({t.name for t in tree.find_all(exp.Table) if t.name and t.name not in ctes})
    return {"tables": tables, "ctes": ctes}


JINJA = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", re.DOTALL)
REF = re.compile(r"ref\(\s*['\"]([^'\"]+)['\"]\s*\)")
SOURCE = re.compile(r"source\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\)")


def chunk_sql(sql: str, metadata: Dict[str, Any], dialect: Optional[str] = None,
              max_chars: int = 12000) -> List[Dict[str, Any]]:
    """Whole statement as the parent chunk, each CTE as a child chunk.

    dbt Jinja is replaced with placeholder names before parsing so sqlglot can
    read the statement; ``ref()`` and ``source()`` targets are kept as metadata.
    """
    source = str(metadata.get("source", ""))
    refs = REF.findall(sql)
    sources = [f"{a}.{b}" for a, b in SOURCE.findall(sql)]

    def jinja_to_name(m: re.Match) -> str:
        r = REF.search(m.group(0))
        if r:
            return r.group(1)
        s = SOURCE.search(m.group(0))
        if s:
            return f"{s.group(1)}__{s.group(2)}"
        return " "

    plain = JINJA.sub(jinja_to_name, sql)
    statements = [s for s in re.split(r";\s*\n", plain) if s.strip()] or [plain]
    chunks: List[Dict[str, Any]] = []
    try:
        import sqlglot
        from sqlglot import exp
    except ImportError:
        sqlglot = None

    original_statements = [s for s in re.split(r";\s*\n", sql) if s.strip()] or [sql]
    for idx, stmt in enumerate(statements):
        text = original_statements[idx] if idx < len(original_statements) else stmt
        parent_id = chunk_id(source, "sql", idx)
        info = sql_tables(stmt, dialect)
        for p_idx, piece in enumerate(_split_long(text, max_chars)):
            chunks.append({
                "content": piece,
                "metadata": {**metadata, "language": "sql", "code_kind": "statement",
                             "tables_read": ",".join(info["tables"]), "ctes": ",".join(info["ctes"]),
                             "dbt_refs": ",".join(refs), "dbt_sources": ",".join(sources),
                             "chunk_method": "sqlglot" if sqlglot else "sql_statement",
                             "chunk_id": parent_id if p_idx == 0 else chunk_id(source, "sql", idx, p_idx),
                             "parent_chunk_id": "" if p_idx == 0 else parent_id},
            })
        if sqlglot is None:
            continue
        try:
            tree = sqlglot.parse_one(stmt, read=dialect)
        except Exception:
            continue
        for cte in tree.find_all(exp.CTE):
            body = cte.this.sql(dialect=dialect, pretty=True)
            chunks.append({
                "content": f"-- CTE {cte.alias_or_name}\n{body}",
                "metadata": {**metadata, "language": "sql", "code_kind": "cte", "symbol": cte.alias_or_name,
                             "tables_read": ",".join(sorted({t.name for t in cte.find_all(exp.Table)})),
                             "chunk_method": "sqlglot", "parent_chunk_id": parent_id,
                             "chunk_id": chunk_id(source, "sql", idx, "cte", cte.alias_or_name)},
            })
    return chunks


def chunk_dbt_yaml(text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One chunk per model, source or macro described in a dbt YAML file."""
    try:
        import yaml
        data = yaml.safe_load(text) or {}
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    source = str(metadata.get("source", ""))
    chunks = []
    for section in ("models", "seeds", "snapshots", "macros", "sources"):
        for item in data.get(section) or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            lines = [f"dbt {section[:-1]}: {item['name']}"]
            if item.get("description"):
                lines.append(f"Description: {str(item['description']).strip()}")
            for col in item.get("columns") or item.get("tables") or []:
                if isinstance(col, dict) and col.get("name"):
                    desc = str(col.get("description") or "").strip().replace("\n", " ")
                    lines.append(f"- {col['name']}: {desc}" if desc else f"- {col['name']}")
            chunks.append({
                "content": "\n".join(lines),
                "metadata": {**metadata, "language": "yaml", "code_kind": f"dbt_{section[:-1]}_yaml",
                             "dbt_name": item["name"], "chunk_method": "dbt_yaml",
                             "chunk_id": chunk_id(source, "yml", section, item["name"])},
            })
    return chunks


def chunk_by_structure(content: str, metadata: Dict[str, Any], max_chars: int = 3000) -> List[Dict[str, Any]]:
    """Pick the right chunker from the file type; empty list means 'use the default'."""
    file_type = str(metadata.get("file_type") or "").lower()
    path = str(metadata.get("file_path") or metadata.get("source") or "").lower()
    if not file_type and "." in path:
        file_type = "." + path.rsplit(".", 1)[-1]
    if file_type == ".py":
        return chunk_python(content, metadata, max_chars=max(max_chars, 4000))
    if file_type == ".sql":
        return chunk_sql(content, metadata)
    if file_type in {".yml", ".yaml"}:
        return chunk_dbt_yaml(content, metadata)
    if file_type in {".md", ".markdown"} or metadata.get("source_type") == "docs_site":
        return chunk_markdown(content, metadata, max_chars=max_chars)
    return []
