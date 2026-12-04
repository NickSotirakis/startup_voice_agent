from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Placeholder the result uses for anything that did not come up in the
# conversation (shown as-is for facts; as a name it means "no name").
NOT_DISCUSSED = "nicht besprochen"


def known(value: str | None) -> str | None:
    """The value, or None if it is empty or the placeholder."""
    return value if value and value.strip().lower() != NOT_DISCUSSED else None


class TopicState(BaseModel):
    topic_id: str = Field(description="ID des Themas aus dem Fragenkatalog")
    status: Literal["offen", "vage", "geklärt"] = Field(
        description="offen = noch nicht angesprochen; vage = angesprochen, aber unkonkret/ohne Zahlen; "
                    "geklärt = belastbare, konkrete Angaben liegen vor")
    follow_ups: int = Field(default=0, description="Wie oft der Agent zu diesem Thema schon gezielt nachgehakt hat")
    notes: str = Field(default="", description="Stichpunkte der bisherigen Fakten, knapp, getrennt durch \";\"")


class Dossier(BaseModel):
    """Running state of the interview, maintained by the background tracker."""
    startup_name: str | None = None
    sector: str | None = None
    stage: str | None = None
    topics: list[TopicState] = Field(default_factory=list)


class StartupProfile(BaseModel):
    """Structured result of the interview (bonus: tool calling)."""
    startup_name: str = Field(description="Name des Startups")
    sector: str = Field(description="Branche / Sektor, z. B. B2B SaaS, Fintech, Climate")
    stage: str = Field(description="Entwicklungsstand / Phase, z. B. Idee, MVP, Pre-Seed, Seed, Series A")
    team: str = Field(description="Gründer, Hintergründe, Teamgröße")
    product: str = Field(description="Problem, Lösung, Produkt und Entwicklungsstand")
    traction: str = Field(description="Kunden, Umsatz, Wachstum, Piloten – mit Zahlen falls genannt")
    market: str = Field(description="Markt, Zielsegment, Marktgröße")
    competition: str = Field(description="Wettbewerber und Differenzierung")
    funding_need: str = Field(description="Kapitalbedarf und Verwendung der Mittel")
    planned_round: str = Field(description="Geplante Runde, Bewertung, Timing, bereits zugesagte Investoren")
    next_step: str = Field(description="Vereinbarter oder empfohlener nächster Schritt")
    summary: str = Field(description="Zusammenfassung in 3–5 Sätzen")
    open_questions: list[str] = Field(default_factory=list, description="Was offen oder vage geblieben ist")

