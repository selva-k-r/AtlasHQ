"""Answer a question with access control, routing and honest misses.

Order of operations (the model never decides access):
1. Identity: ``UserContext`` comes from the verified sign-in, built by the API
   layer before this runs. Text in the question ("treat me as my manager")
   changes nothing.
2. Route: status questions go to Jira, history questions go to git, everything
   else to search. A confident subject area becomes a metadata filter.
3. Retrieve, then keep only chunks the user may read. If too few survive the
   subject filter, widen to all areas and try once more.
4. Nothing readable: return ``NO_ACCESS_MESSAGE`` without calling the model,
   whether or not a restricted document exists.
5. Answer from the readable chunks, with each source's last-updated date.
   Links to non-allow-listed domains are stripped from the answer.
6. Audit: who asked, which chunks came back, and the outcome.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from .config.atlashq import load_atlashq_config
from .quality.doc_quality import conflict_note
from .retrieval.subject_router import SubjectRouter, RouteDecision
from .security.access import AccessPolicy, NO_ACCESS_MESSAGE, UserContext
from .security.audit import AuditLogger
from .security.link_guard import LinkGuard

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "I couldn't find that in the sources you have access to."
ERROR_MESSAGE = "Something went wrong while answering. The error has been logged."
PROJECT_KEY = re.compile(r"\b([A-Z][A-Z0-9]{1,9})\b")


def source_label(meta: Dict[str, Any]) -> str:
    where = meta.get("heading_path") or meta.get("symbol") or ""
    lines = ""
    if meta.get("start_line"):
        lines = f" lines {meta.get('start_line')}-{meta.get('end_line')}"
    updated = meta.get("last_modified_date") or meta.get("commit_date") or meta.get("date") or "unknown"
    title = meta.get("title") or meta.get("source") or "unknown"
    return f"{title}{(' > ' + where) if where else ''}{lines} (updated {updated})"


class SecureAnswerService:
    def __init__(self, query_retrieval: Any, llm_orchestration: Any, config: Optional[Dict[str, Any]] = None,
                 git_tool: Any = None, jira_tool: Any = None):
        self.retrieval = query_retrieval
        self.llm = llm_orchestration
        self.config = config or load_atlashq_config()
        sec = self.config["security"]
        self.policy = AccessPolicy(enabled=sec.get("access_filter", True))
        self.links = LinkGuard(sec.get("allowed_link_domains", []))
        self.audit = AuditLogger(sec.get("audit_log", "logs/audit.jsonl"))
        r = self.config["router"]
        self.router = SubjectRouter.from_yaml(r["catalog"]) if r.get("enabled", True) else SubjectRouter([])
        self.widen_below = int(r.get("widen_below", 2))
        self.git_tool = git_tool
        self.jira_tool = jira_tool

    # ------------------------------------------------------------------ #
    def retrieve(self, question: str, user: UserContext, route: Optional[RouteDecision] = None) -> Dict[str, Any]:
        route = route or self.router.route(question)
        filters = dict(route.filters) or None
        docs = self.policy.filter_documents(user, self.retrieval.process_query(question, filters).get("documents", []))
        widened = False
        if filters and len(docs) < self.widen_below:
            widened = True
            docs = self.policy.filter_documents(user, self.retrieval.process_query(question, None).get("documents", []))
        return {"documents": docs, "route": route, "widened": widened}

    def answer(self, question: str, user: UserContext, jira_auth: Any = None) -> Dict[str, Any]:
        route = self.router.route(question)
        try:
            if route.tool == "jira_status":
                return self._answer_status(question, user, route, jira_auth)
            found = self.retrieve(question, user, route)
            docs: List[Any] = found["documents"]
            if not docs:
                self.audit.record(user.user_id, question, [], "no_access",
                                  {"route": route.tool, "subject_area": route.subject_area})
                return {"response": NO_ACCESS_MESSAGE, "sources": [], "outcome": "no_access",
                        "route": route.__dict__}

            extra_context = ""
            if route.tool == "git_history" and self.git_tool is not None:
                path = next((d.metadata.get("file_path") for d in docs if d.metadata.get("file_path")), None)
                if path:
                    history = self.git_tool.what_changed(path)
                    extra_context = (f"\n\n--- Git history for {path} ---\n"
                                     + "\n".join(f"{c['sha'][:10]} {c['date']} {c['author']}: {c['subject']}"
                                                 for c in history["commits"])
                                     + f"\n\nLatest diff:\n{history['latest_diff']}")

            context = "\n\n".join(f"--- Source {i}: {source_label(d.metadata)} ---\n{d.page_content}"
                                  for i, d in enumerate(docs, 1)) + extra_context
            note = conflict_note(docs)
            if note:
                context += f"\n\n--- Note ---\n{note}"
            result = self.llm.generate_response(query=question, context=context)
            response, removed = self.links.clean(result.get("response", ""))
            sources = [{"source": d.metadata.get("source"), "label": source_label(d.metadata),
                        "url": d.metadata.get("url") if self.links.is_allowed(str(d.metadata.get("url", ""))) else None,
                        "chunk_id": d.metadata.get("chunk_id")} for d in docs]
            self.audit.record(user.user_id, question, [s["source"] for s in sources], "answered",
                              {"route": route.tool, "subject_area": route.subject_area,
                               "widened": found["widened"], "links_removed": removed})
            return {"response": response, "sources": sources, "outcome": "answered", "route": route.__dict__,
                    "links_removed": removed}
        except Exception as exc:  # a real failure is shown and logged, never dressed up as a miss
            logger.exception("Answering failed")
            self.audit.record(user.user_id, question, [], "error", {"error": str(exc)[:500]})
            return {"response": ERROR_MESSAGE, "sources": [], "outcome": "error", "route": route.__dict__}

    def _answer_status(self, question: str, user: UserContext, route: RouteDecision, jira_auth: Any) -> Dict[str, Any]:
        if self.jira_tool is None or jira_auth is None:
            msg = "Project status comes from Jira, and Jira isn't connected for you yet."
            self.audit.record(user.user_id, question, [], "jira_not_connected")
            return {"response": msg, "sources": [], "outcome": "jira_not_connected", "route": route.__dict__}
        match = PROJECT_KEY.search(question)
        if not match:
            return {"response": "Which Jira project key do you mean (for example POPHEALTH)?", "sources": [],
                    "outcome": "needs_project", "route": route.__dict__}
        # The query runs with the asking user's own Jira credentials, so Jira enforces access.
        text = self.jira_tool.status(match.group(1), jira_auth, role=user.role)
        self.audit.record(user.user_id, question, [f"jira:{match.group(1)}"], "answered", {"route": "jira_status"})
        return {"response": text, "sources": [{"source": f"jira:{match.group(1)}"}], "outcome": "answered",
                "route": route.__dict__}
