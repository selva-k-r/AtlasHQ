"""Project status questions go to Jira, and the counts are computed in code.

The model only writes the summary on top of numbers this module computed, so
"8 of 16 tickets done, 50%" is never guessed. The query runs with the asking
user's own Jira credentials (or an OAuth token for that user), so they only see
projects they can open in Jira.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

FIELDS = ["summary", "status", "assignee", "creator", "issuetype", "labels", "fixVersions",
          "customfield_10020", "customfield_10016", "duedate", "created", "updated", "priority"]
# customfield_10020 (Sprint) and customfield_10016 (Story points) are the usual Jira Cloud ids;
# confirm them per site with GET /rest/api/3/field.
DONE_CATEGORY = "done"
PROJECT_KEY = re.compile(r"^[A-Z][A-Z0-9_]{1,9}$")


def build_jql(project_key: str, open_sprints_only: bool = True, extra: str = "") -> str:
    if not PROJECT_KEY.match(project_key):
        raise ValueError(f"Not a Jira project key: {project_key!r}")
    jql = f"project = {project_key}"
    if open_sprints_only:
        jql += " AND sprint in openSprints()"
    if extra:
        jql += f" AND ({extra})"
    return jql + " ORDER BY status ASC"


@dataclass
class StatusSummary:
    project: str
    total: int
    done: int
    in_progress: int
    to_do: int
    percent_done: float
    story_points_total: float
    story_points_done: float
    by_assignee: Dict[str, int] = field(default_factory=dict)
    blockers: List[str] = field(default_factory=list)
    overdue: List[str] = field(default_factory=list)


def summarize_issues(project: str, issues: List[Dict[str, Any]], today: Optional[str] = None) -> StatusSummary:
    done = in_progress = to_do = 0
    sp_total = sp_done = 0.0
    assignees: Counter = Counter()
    blockers, overdue = [], []
    for issue in issues:
        f = issue.get("fields") or {}
        category = ((f.get("status") or {}).get("statusCategory") or {}).get("key", "")
        points = f.get("customfield_10016") or 0
        try:
            points = float(points)
        except (TypeError, ValueError):
            points = 0.0
        sp_total += points
        if category == DONE_CATEGORY:
            done += 1
            sp_done += points
        elif category == "indeterminate":
            in_progress += 1
        else:
            to_do += 1
        name = (f.get("assignee") or {}).get("displayName") or "Unassigned"
        if category != DONE_CATEGORY:
            assignees[name] += 1
        labels = [l.lower() for l in f.get("labels") or []]
        priority = ((f.get("priority") or {}).get("name") or "").lower()
        if category != DONE_CATEGORY and ("blocked" in labels or priority in {"blocker", "highest"}):
            blockers.append(f"{issue.get('key')}: {f.get('summary', '')}")
        if today and category != DONE_CATEGORY and f.get("duedate") and f["duedate"] < today:
            overdue.append(f"{issue.get('key')}: due {f['duedate']}")
    total = len(issues)
    return StatusSummary(project, total, done, in_progress, to_do,
                         round(100.0 * done / total, 1) if total else 0.0, sp_total, sp_done,
                         dict(assignees), blockers, overdue)


def render_for_audience(s: StatusSummary, role: str = "member") -> str:
    """A CXO gets status, percent done and risks; a scrum master gets sprint scope and points."""
    head = f"{s.project}: {s.done} of {s.total} tickets done ({s.percent_done}%)."
    risks = f" Blockers: {len(s.blockers)}. Overdue: {len(s.overdue)}."
    if role in {"cxo", "executive", "director"}:
        return head + risks
    lines = [head + risks,
             f"In progress {s.in_progress}, to do {s.to_do}.",
             f"Story points {s.story_points_done:g} of {s.story_points_total:g} done."]
    if s.by_assignee:
        lines.append("Open work by assignee: " + ", ".join(f"{k} {v}" for k, v in sorted(s.by_assignee.items())))
    lines += [f"- Blocker {b}" for b in s.blockers] + [f"- Overdue {o}" for o in s.overdue]
    return "\n".join(lines)


class JiraStatusTool:
    """Runs JQL through the Jira Cloud REST API with the asking user's own token."""

    def __init__(self, base_url: str, session: Any = None):
        self.base_url = base_url.rstrip("/")
        if session is None:
            import requests
            session = requests.Session()
        self.session = session

    def search(self, jql: str, auth: Any, max_results: int = 100) -> List[Dict[str, Any]]:
        issues, token = [], None
        while True:
            body = {"jql": jql, "fields": FIELDS, "maxResults": max_results}
            if token:
                body["nextPageToken"] = token
            resp = self.session.post(f"{self.base_url}/rest/api/3/search/jql", json=body, auth=auth, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            issues.extend(data.get("issues") or [])
            token = data.get("nextPageToken")
            if not token or data.get("isLast", True):
                return issues

    def status(self, project_key: str, auth: Any, role: str = "member", today: Optional[str] = None) -> str:
        issues = self.search(build_jql(project_key), auth)
        return render_for_audience(summarize_issues(project_key, issues, today), role)
