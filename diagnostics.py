"""Black-box diagnostics for the WorkScope search pipeline.

A single :class:`DiagnosticTrace` object follows one search through every stage
so the owner can see **all** warnings and errors at once — from the Serper HTTP
codes down to Telegram delivery — instead of the first failure hiding the rest.

The trace is carried through the pipeline with a :mod:`contextvars` variable so
individual parsers (Serper, enrichment) and the LLM service can append to it
without every callable having to grow an extra argument.
"""

from __future__ import annotations

import html
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional

# Current in-flight trace (inherited by child tasks created with asyncio.gather).
_current_trace: ContextVar[Optional["DiagnosticTrace"]] = ContextVar(
    "workscope_trace", default=None
)
# Most recent completed trace, replayed on demand by the /diag admin command.
_last_trace: Optional["DiagnosticTrace"] = None


def get_trace() -> Optional["DiagnosticTrace"]:
    """Return the trace for the current search, or None outside a search."""
    return _current_trace.get()


def set_trace(trace: "DiagnosticTrace") -> Any:
    """Install ``trace`` as the current trace; returns a reset token."""
    return _current_trace.set(trace)


def reset_trace(token: Any) -> None:
    """Restore the previous trace using a token from :func:`set_trace`."""
    _current_trace.reset(token)


def set_last_trace(trace: "DiagnosticTrace") -> None:
    """Remember the last finished trace for the /diag command."""
    global _last_trace
    _last_trace = trace


def get_last_trace() -> Optional["DiagnosticTrace"]:
    """Return the most recent finished trace (or None if no search ran yet)."""
    return _last_trace


@dataclass
class DiagnosticTrace:
    """End-to-end record of one search across all five pipeline stages.

    Stages: (1) Serper queries & HTTP codes, (2) listing expansion, (3) HTML
    enrichment, (4) Groq primary/fallback status & raw rejection reason and
    (5) DB/Telegram delivery. Any stage can append warnings/errors; the report
    shows every one of them.
    """

    filters: dict[str, Any] = field(default_factory=dict)

    # Stage 1 — Serper queries.
    serper: list[dict[str, Any]] = field(default_factory=list)
    serper_kept: int = 0
    hh_kept: int = 0

    # Stage 2 — listing-page expansion.
    listing_pages: int = 0
    expanded: int = 0

    # Stage 3 — HTML enrichment.
    enrich_ok: int = 0
    enrich_fail: int = 0

    # Stage 4 — Groq / LLM.
    llm_model: str = ""
    llm_primary: str = ""
    llm_fallback: str = ""
    llm_reason: str = ""

    # Counts + delivery.
    raw_count: int = 0
    profile_count: int = 0
    candidate_count: int = 0
    delivery: str = ""

    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def warn(self, stage: str, message: str) -> None:
        """Record a non-fatal warning tagged with its pipeline stage."""
        self.warnings.append(f"[{stage}] {message}")

    def error(self, stage: str, message: str) -> None:
        """Record an error tagged with its pipeline stage."""
        self.errors.append(f"[{stage}] {message}")

    @property
    def has_problems(self) -> bool:
        """True when the report should be sent (any issue or zero candidates)."""
        return bool(self.warnings or self.errors) or self.candidate_count == 0

    @property
    def should_auto_report(self) -> bool:
        """True only for an automatic send: 0 candidates delivered AND a hard error.

        The black-box report is otherwise strictly manual — the admin replays it
        on demand with /diag — so routine warnings never spam the owner.
        """
        return self.candidate_count == 0 and bool(self.errors)

    def _filters_line(self) -> str:
        f = self.filters or {}
        city = f.get("city") or "—"
        role = " ".join(str(k) for k in (f.get("keywords") or [])) or "—"
        exp = "нужен" if f.get("experience_required") else "не нужен"
        salary = f.get("salary_max")
        salary_text = f"{salary} ₽" if salary else "—"
        return (
            f"Город: <b>{html.escape(str(city))}</b> · "
            f"Роль: <b>{html.escape(role)}</b> · "
            f"Опыт: {exp} · Бюджет: {salary_text}"
        )

    def render(self) -> str:
        """Render the full black-box report as an HTML Telegram message."""
        lines: list[str] = ["🧪 <b>WorkScope — black-box диагностика</b>", self._filters_line(), ""]

        # 1. Serper queries & HTTP codes.
        lines.append("<b>1. Serper — запросы и HTTP-коды:</b>")
        if self.serper:
            for q in self.serper:
                lines.append(
                    "• "
                    f"<code>{html.escape(str(q.get('query', '?')))}</code> → "
                    f"HTTP {q.get('http', '?')}, найдено {q.get('organic', 0)}, "
                    f"отобрано {q.get('kept', 0)}"
                )
        else:
            lines.append("• нет данных (ключ не задан или запросы не выполнялись)")
        lines.append(
            f"Итог Serper: <b>{self.serper_kept}</b> резюме, HH-fallback: "
            f"<b>{self.hh_kept}</b>"
        )
        lines.append("")

        # 2. Listing expansion.
        lines.append("<b>2. Расширение страниц-подборок:</b>")
        lines.append(
            f"• подборок распознано: <b>{self.listing_pages}</b>, "
            f"индивидуальных кандидатов получено: <b>{self.expanded}</b>"
        )
        lines.append("")

        # 3. HTML enrichment.
        lines.append("<b>3. Обогащение HTML профилей:</b>")
        lines.append(
            f"• успешно: <b>{self.enrich_ok}</b>, ошибок: <b>{self.enrich_fail}</b>"
        )
        lines.append("")

        # 4. Groq / LLM.
        lines.append("<b>4. Groq / LLM:</b>")
        lines.append(f"• модель: <code>{html.escape(self.llm_model or '—')}</code>")
        lines.append(f"• основной вызов: {html.escape(self.llm_primary or '—')}")
        lines.append(f"• fallback: {html.escape(self.llm_fallback or '—')}")
        if self.llm_reason:
            lines.append(f"• причина отказа: {html.escape(self.llm_reason)}")
        lines.append("")

        # 5. Delivery.
        lines.append("<b>5. Доставка (DB/Telegram):</b>")
        lines.append(f"• {html.escape(self.delivery or '—')}")
        lines.append(
            f"• собрано резюме: <b>{self.raw_count}</b>, к оценке: "
            f"<b>{self.profile_count}</b>, показано: <b>{self.candidate_count}</b>"
        )
        lines.append("")

        # Every warning / error across every stage, simultaneously.
        lines.append(f"⚠️ <b>Предупреждения ({len(self.warnings)}):</b>")
        if self.warnings:
            lines.extend(f"• {html.escape(w)}" for w in self.warnings)
        else:
            lines.append("• нет")
        lines.append("")
        lines.append(f"❌ <b>Ошибки ({len(self.errors)}):</b>")
        if self.errors:
            lines.extend(f"• {html.escape(e)}" for e in self.errors)
        else:
            lines.append("• нет")

        return "\n".join(lines)
