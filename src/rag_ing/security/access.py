"""Permission-aware retrieval.

At ingest every chunk carries the groups allowed to read it (``allowed_groups``).
At query time the caller's groups come from the verified sign-in (for example
Microsoft Entra ID, nested groups resolved by the caller of this module), and
only chunks that share a group with the caller are kept.

Rules that keep this safe:
- Fail closed: a chunk with no ``allowed_groups`` is only visible when the
  policy explicitly allows public content (``public_group`` on the chunk).
- Identity never comes from the question text. ``UserContext`` is built from the
  token or request headers by the API layer, before retrieval runs.
- When nothing is visible, the answer is the same whether a restricted document
  exists or not, so a miss never confirms that a document exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

NO_ACCESS_MESSAGE = (
    "I couldn't find anything on this that you have access to. "
    "If you think you should have access, ask the owner of the space or repository."
)

PUBLIC_GROUP = "public"
GROUP_SEPARATOR = ","


def _as_set(value: Any) -> Set[str]:
    """Read allowed groups stored as a list or as a comma-separated string.

    Vector stores such as Chroma only keep scalar metadata, so groups are
    stored as ``",group-a,group-b,"`` (leading and trailing separators make a
    substring match on ``",group-a,"`` exact).
    """
    if value is None:
        return set()
    if isinstance(value, str):
        return {g.strip() for g in value.split(GROUP_SEPARATOR) if g.strip()}
    if isinstance(value, Iterable):
        return {str(g).strip() for g in value if str(g).strip()}
    return {str(value)}


def encode_groups(groups: Iterable[str]) -> str:
    """Encode groups for scalar metadata: ``,a,b,`` (sorted, de-duplicated)."""
    clean = sorted({g.strip() for g in groups if g and g.strip()})
    return GROUP_SEPARATOR + GROUP_SEPARATOR.join(clean) + GROUP_SEPARATOR if clean else ""


@dataclass(frozen=True)
class UserContext:
    """Who is asking, as verified by the sign-in, not as claimed in the prompt."""

    user_id: str
    groups: frozenset = field(default_factory=frozenset)
    role: str = "member"  # used to pick the summary style (for example cxo, scrum_master)

    @classmethod
    def from_claims(cls, claims: Dict[str, Any], extra_groups: Sequence[str] = ()) -> "UserContext":
        """Build from verified token claims.

        If the token carries a groups overage marker (``_claim_names.groups``),
        the caller must resolve the full, transitive group list through Microsoft
        Graph and pass it as ``extra_groups``; this method refuses to guess.
        """
        user_id = str(claims.get("oid") or claims.get("sub") or "").strip()
        if not user_id:
            raise ValueError("Token claims carry no user id (oid or sub)")
        overage = "groups" in (claims.get("_claim_names") or {})
        if overage and not extra_groups:
            raise ValueError("Groups overage in token: resolve transitive groups through Microsoft Graph first")
        groups = set(_as_set(claims.get("groups"))) | set(extra_groups) | {PUBLIC_GROUP}
        return cls(user_id=user_id, groups=frozenset(groups), role=str(claims.get("atlashq_role", "member")))

    @classmethod
    def anonymous(cls) -> "UserContext":
        return cls(user_id="anonymous", groups=frozenset({PUBLIC_GROUP}))


class AccessPolicy:
    """Decides which chunks a user may see. Pure code: the model never decides access."""

    def __init__(self, enabled: bool = True, metadata_key: str = "allowed_groups"):
        self.enabled = enabled
        self.metadata_key = metadata_key

    def allowed_groups(self, metadata: Dict[str, Any]) -> Set[str]:
        return _as_set(metadata.get(self.metadata_key))

    def can_read(self, user: UserContext, metadata: Dict[str, Any]) -> bool:
        if not self.enabled:
            return True
        allowed = self.allowed_groups(metadata)
        if not allowed:  # fail closed
            return False
        return bool(allowed & set(user.groups))

    def filter_documents(self, user: UserContext, documents: List[Any]) -> List[Any]:
        """Keep only documents whose metadata grants the user access."""
        return [d for d in documents if self.can_read(user, getattr(d, "metadata", d) or {})]

    def vector_store_filter(self, user: UserContext) -> Optional[Dict[str, Any]]:
        """A pre-filter for stores that support ``$in`` on a list field.

        Chroma keeps scalar metadata only, so this returns None there and
        ``filter_documents`` trims after a widened search instead. Stores with
        list fields (Azure AI Search ``search.in``, Elastic terms) should use it.
        """
        if not self.enabled:
            return None
        return {self.metadata_key: {"$in": sorted(user.groups)}}


def tag_allowed_groups(metadata: Dict[str, Any], groups: Iterable[str]) -> Dict[str, Any]:
    """Return metadata with ``allowed_groups`` set from the source's access rules."""
    updated = dict(metadata)
    updated["allowed_groups"] = encode_groups(groups)
    return updated
