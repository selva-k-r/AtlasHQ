"""Build the caller's identity from the request, never from the question text.

Behind Azure App Service authentication ("Easy Auth") the platform validates the
Microsoft Entra sign-in and passes the claims in the ``X-MS-CLIENT-PRINCIPAL``
header (base64 JSON). Only trust that header when the app is deployed behind
that layer (``security.trust_platform_identity: true``); otherwise every caller
is anonymous and sees public content only.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Dict, Mapping, Sequence

from .access import UserContext


def claims_from_client_principal(header_value: str) -> Dict[str, Any]:
    data = json.loads(base64.b64decode(header_value).decode("utf-8"))
    claims: Dict[str, Any] = {}
    groups = []
    for c in data.get("claims", []):
        typ, val = c.get("typ", ""), c.get("val", "")
        short = typ.rsplit("/", 1)[-1]
        if short in {"groups", "group"}:
            groups.append(val)
        elif short in {"objectidentifier", "oid"}:
            claims["oid"] = val
        elif short == "_claim_names":
            claims["_claim_names"] = json.loads(val) if val.startswith("{") else {"groups": val}
        else:
            claims.setdefault(short, val)
    claims["groups"] = groups
    return claims


def user_from_headers(headers: Mapping[str, str], trust_platform_identity: bool,
                      resolve_groups=None) -> UserContext:
    """``resolve_groups(oid) -> list`` returns transitive groups from Microsoft Graph on overage."""
    principal = headers.get("x-ms-client-principal") or headers.get("X-MS-CLIENT-PRINCIPAL")
    if not trust_platform_identity or not principal:
        return UserContext.anonymous()
    claims = claims_from_client_principal(principal)
    extra: Sequence[str] = ()
    if "groups" in (claims.get("_claim_names") or {}) and resolve_groups is not None:
        extra = resolve_groups(claims.get("oid"))
    return UserContext.from_claims(claims, extra_groups=extra)
