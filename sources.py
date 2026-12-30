"""Keeps track of the URLs the tools really returned, and checks citations."""

import re
from contextvars import ContextVar
from threading import Lock

# [1], [1, 2] and the 【1】 style that gpt-oss models sometimes write.
CITATION = re.compile(r"([ \t]*)[\[【]\s*(\d+(?:\s*,\s*\d+)*)\s*(?:†[^\]】]*)?[\]】]")
# Code blocks and inline code are left alone, so list[0] is not a citation.
CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


class SourceRegistry:
    def __init__(self) -> None:
        self._lock = Lock()  # the agent may run tools in parallel
        self._sources: list[tuple[str, str]] = []  # (title, url)

    def add(self, title: str, url: str) -> int:
        """Record a source and return its number. Repeated URLs keep one number."""
        with self._lock:
            for number, (_, known) in enumerate(self._sources, start=1):
                if known == url:
                    return number
            self._sources.append((title.strip() or url, url))
            return len(self._sources)

    def all(self) -> list[tuple[str, str]]:
        return list(self._sources)

    def strip(self, text: str) -> str:
        """Remove every citation, for text shown without a source list."""
        return CITATION.sub("", text)

    def check(self, text: str) -> tuple[str, list[tuple[str, str]], int]:
        """Remove citations that match no source and renumber the rest.

        Returns (cleaned text, cited sources in order, number of bad citations).
        """
        cited: list[int] = []
        rejected = 0

        def replace(match: re.Match) -> str:
            nonlocal rejected
            kept = []
            for number in (int(n) for n in match.group(2).split(",")):
                if not 1 <= number <= len(self._sources):
                    rejected += 1
                    continue
                if number not in cited:
                    cited.append(number)
                kept.append(f"[{cited.index(number) + 1}]")
            return match.group(1) + "".join(kept) if kept else ""

        parts = CODE.split(text)
        parts[::2] = [CITATION.sub(replace, part) for part in parts[::2]]
        return "".join(parts), [self._sources[n - 1] for n in cited], rejected


class CurrentRegistry:
    """Gives each research run (and each web user) its own SourceRegistry."""

    def __init__(self) -> None:
        self._current: ContextVar[SourceRegistry] = ContextVar("sources")

    def clear(self) -> None:
        self._current.set(SourceRegistry())

    def __getattr__(self, name: str):
        if self._current.get(None) is None:
            self.clear()
        return getattr(self._current.get(), name)


registry = CurrentRegistry()
