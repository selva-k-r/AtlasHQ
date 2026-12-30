"""Strip links and images that point outside the organization's own domains.

Defends against indirect prompt injection: a planted page that tells the model
to render an image whose URL carries the user's data. Only links to allow-listed
hosts (and their subdomains) survive; every other link keeps its text and loses
its URL, and every other image is removed.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Tuple
from urllib.parse import urlparse

MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MD_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_IMG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HTML_LINK = re.compile(r"<a\b[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
BARE_URL = re.compile(r"(?<![(\"'=])\bhttps?://[^\s<>()\"']+")


class LinkGuard:
    def __init__(self, allowed_domains: Iterable[str]):
        self.allowed = {d.lower().lstrip(".") for d in allowed_domains if d}

    def is_allowed(self, url: str) -> bool:
        try:
            parsed = urlparse(url)
        except ValueError:
            return False
        if parsed.scheme not in {"http", "https"}:
            return False
        host = (parsed.hostname or "").lower()
        return any(host == d or host.endswith("." + d) for d in self.allowed)

    def clean(self, text: str) -> Tuple[str, List[str]]:
        """Return the cleaned text and the list of URLs removed."""
        removed: List[str] = []

        def image(m: re.Match) -> str:
            if self.is_allowed(m.group(2)):
                return m.group(0)
            removed.append(m.group(2))
            return ""

        def link(m: re.Match) -> str:
            if self.is_allowed(m.group(2)):
                return m.group(0)
            removed.append(m.group(2))
            return m.group(1)

        def html_img(m: re.Match) -> str:
            src = re.search(r"src=[\"']([^\"']+)[\"']", m.group(0), re.IGNORECASE)
            if src and self.is_allowed(src.group(1)):
                return m.group(0)
            removed.append(src.group(1) if src else m.group(0))
            return ""

        def html_link(m: re.Match) -> str:
            if self.is_allowed(m.group(1)):
                return m.group(0)
            removed.append(m.group(1))
            return m.group(2)

        def bare(m: re.Match) -> str:
            if self.is_allowed(m.group(0)):
                return m.group(0)
            removed.append(m.group(0))
            return "[link removed]"

        out = MD_IMAGE.sub(image, text or "")
        out = MD_LINK.sub(link, out)
        out = HTML_IMG.sub(html_img, out)
        out = HTML_LINK.sub(html_link, out)
        out = BARE_URL.sub(bare, out)
        return out, removed
