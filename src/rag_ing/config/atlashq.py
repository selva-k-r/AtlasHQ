"""Settings for the AtlasHQ controls (security, routing, freshness), read from the
``atlashq:`` section of config.yaml with safe defaults. Kept apart from the
pydantic Settings so older config files keep working unchanged."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULTS: Dict[str, Any] = {
    "security": {
        "access_filter": True,           # fail closed: chunks without allowed_groups are hidden
        "default_groups": ["public"],    # groups given to sources with no access rules (public demo data)
        "mask_pii": True,
        "use_presidio": True,
        "allowed_link_domains": ["thetuvaproject.com", "github.com", "atlassian.net", "dev.azure.com"],
        "audit_log": "logs/audit.jsonl",
        "trust_platform_identity": False,  # true only behind Azure App Service authentication
    },
    "router": {"enabled": True, "catalog": "config/subject_areas.yaml", "widen_below": 2},
    "retrieval": {"bm25": True, "structured_chunking": True},
    "quality": {"enabled": True, "stale_after_days": 365, "near_duplicate_threshold": 0.9},
    "freshness": {"target_minutes": 15, "log": "logs/freshness.jsonl", "ledger": "data/change_ledger.sqlite",
                  "indexed_branches": ["refs/heads/main"]},
    "tools": {"git_repo_dir": "", "jira_base_url": ""},
}


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


@lru_cache(maxsize=4)
def load_atlashq_config(path: str = "config.yaml") -> Dict[str, Any]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _merge(DEFAULTS, (data or {}).get("atlashq") or {})
