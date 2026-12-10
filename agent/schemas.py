"""Contracts between the model, the code that checks it, and the eval suite."""
from enum import Enum
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


class Status(str, Enum):
    answered = "answered"
    needs_clarification = "needs_clarification"
    cannot_answer = "cannot_answer"


class KeyNumber(BaseModel):
    label: str = Field(description="What the number is, e.g. 'net revenue 2010'")
    value: float
    unit: Optional[str] = Field(default=None, description="e.g. 'GBP', 'customers', '%'")


class AgentAnswer(BaseModel):
    """The only shape the agent is allowed to return."""

    status: Status
    answer: str = Field(description="One or two plain sentences for the ops team.")
    # Machine-checkable result: a number, a ranked list of names, or a single name.
    result: Union[float, list[str], str, None] = None
    key_numbers: list[KeyNumber] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    clarifying_question: Optional[str] = None
    # Set by our code, never by the model (submit_answer's strict schema has no such fields).
    needs_review: bool = False
    code_checks: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def status_matches_fields(self):
        if self.status == Status.answered:
            if self.result is None:
                raise ValueError("status 'answered' requires a non-null 'result'")
            if not self.key_numbers:
                raise ValueError("status 'answered' requires at least one key_number")
        if self.status == Status.needs_clarification and not self.clarifying_question:
            raise ValueError("status 'needs_clarification' requires 'clarifying_question'")
        return self


class ToolResult(BaseModel):
    ok: bool
    stdout: str
    stderr: str
    duration_s: float
    truncated: bool = False
    timed_out: bool = False
