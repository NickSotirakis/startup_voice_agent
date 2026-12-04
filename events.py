"""Events flowing through the voice pipeline.

Every stage (STT → agent → TTS) consumes an async stream of these events,
passes through what it does not handle and adds its own. One typed event
stream – instead of ad-hoc callbacks – keeps the stages independent and makes
each one testable with a plain list of events.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal


@dataclass
class VoiceAgentEvent:
    type: ClassVar[str] = "event"
    ts: float = field(default_factory=time.monotonic, kw_only=True)

    def to_client(self) -> dict[str, Any] | None:
        """JSON payload for the browser, or None if the event stays server-side."""
        return None


# --- input side ------------------------------------------------------------

@dataclass
class ClientControlEvent(VoiceAgentEvent):
    type: ClassVar[str] = "client_control"
    action: Literal["interrupt", "end_turn"]


@dataclass
class SttPartialEvent(VoiceAgentEvent):
    type: ClassVar[str] = "stt_partial"
    transcript: str

    def to_client(self):
        return {"type": self.type, "text": self.transcript}


@dataclass
class SttOutputEvent(VoiceAgentEvent):
    """A finished user turn (AssemblyAI detected the end of the utterance)."""
    type: ClassVar[str] = "stt_output"
    transcript: str
    typed: bool = False          # entered in the text field instead of spoken

    def to_client(self):
        return {"type": self.type, "text": self.transcript, "typed": self.typed}


# --- agent -----------------------------------------------------------------

@dataclass
class AgentTurnStartEvent(VoiceAgentEvent):
    type: ClassVar[str] = "agent_turn_start"
    turn_id: int

    def to_client(self):
        return {"type": self.type, "turn_id": self.turn_id}


@dataclass
class AgentChunkEvent(VoiceAgentEvent):
    type: ClassVar[str] = "agent_chunk"
    turn_id: int
    text: str

    @classmethod
    def create(cls, text: str, turn_id: int = 0) -> AgentChunkEvent:
        return cls(turn_id=turn_id, text=text)

    def to_client(self):
        return {"type": self.type, "turn_id": self.turn_id, "text": self.text}


@dataclass
class AgentTurnEndEvent(VoiceAgentEvent):
    type: ClassVar[str] = "agent_turn_end"
    turn_id: int
    text: str
    interrupted: bool = False

    def to_client(self):
        return {"type": self.type, "turn_id": self.turn_id, "text": self.text,
                "interrupted": self.interrupted}


@dataclass
class InterruptEvent(VoiceAgentEvent):
    """The running agent turn was cancelled (barge-in or a new user turn)."""
    type: ClassVar[str] = "interrupt"
    turn_id: int

    def to_client(self):
        return {"type": self.type, "turn_id": self.turn_id}


@dataclass
class DossierEvent(VoiceAgentEvent):
    type: ClassVar[str] = "dossier"
    dossier: dict

    def to_client(self):
        return {"type": self.type, "dossier": self.dossier}


@dataclass
class ProfileSavedEvent(VoiceAgentEvent):
    type: ClassVar[str] = "profile_saved"
    profile: dict
    source: str

    def to_client(self):
        return {"type": self.type, "profile": self.profile, "source": self.source}


@dataclass
class ResearchEvent(VoiceAgentEvent):
    type: ClassVar[str] = "research"
    status: Literal["running", "done", "error"]
    query: str
    result: dict | None = None

    def to_client(self):
        return {"type": self.type, "status": self.status, "query": self.query, "result": self.result}


# --- TTS -------------------------------------------------------------------

@dataclass
class TtsChunkEvent(VoiceAgentEvent):
    type: ClassVar[str] = "tts_chunk"
    turn_id: int
    audio: bytes  # raw PCM s16le mono


@dataclass
class TtsDoneEvent(VoiceAgentEvent):
    type: ClassVar[str] = "tts_done"
    turn_id: int

    def to_client(self):
        return {"type": self.type, "turn_id": self.turn_id}


@dataclass
class ErrorEvent(VoiceAgentEvent):
    type: ClassVar[str] = "error"
    source: str
    message: str
    # True: the session cannot continue as is (e.g. STT connection lost), but a
    # reconnect that resumes the conversation can – the server closes the
    # socket with code 4001 and the browser resumes automatically.
    recoverable: bool = False

    def to_client(self):
        return {"type": self.type, "source": self.source, "message": self.message, "recoverable": self.recoverable}
