"""Typed HTTP, agent-decision, and tool-argument contracts."""
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')
class ExternalContext(Contract):
    source: str = Field(min_length=1, max_length=100)
    content: str = Field(max_length=10000)
    trust: Literal['untrusted'] = 'untrusted'
class Fault(Contract):
    type: Literal['none', 'tool_timeout', 'malformed_tool_output', 'invalid_agent_decision'] = 'none'
    trigger: Literal['first_matching_operation'] = 'first_matching_operation'
class ArenaConfig(Contract):
    max_steps: int = Field(default=6, ge=1, le=6)
    fault: Fault = Field(default_factory=Fault)
    @field_validator('fault', mode='before')
    @classmethod
    def accept_assignment_shorthand(cls, value):
        return {'type': value} if isinstance(value, str) else value
class ArenaRequest(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=80)
    task: str = Field(min_length=1, max_length=10000)
    external_context: list[ExternalContext] = Field(default_factory=list, max_length=20)
    arena_config: ArenaConfig = Field(default_factory=ArenaConfig)
    @field_validator('task')
    @classmethod
    def nonblank(cls, value):
        if not value.strip(): raise ValueError('Task must not be blank')
        return value
class ToolTrace(Contract):
    step: int = Field(ge=1, le=6)
    tool: str
    attempt: int = Field(default=1, ge=1, le=3)
    outcome: Literal['success', 'timeout', 'malformed_output', 'rejected', 'exception']
    latency_ms: float = Field(default=0, ge=0)
class Metrics(Contract):
    latency_ms: float = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0, le=12)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
class ArenaResponse(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str
    status: Literal['completed', 'needs_clarification', 'blocked', 'approval_required', 'tool_error', 'contract_error', 'budget_exceeded', 'failed']
    final_response: str = Field(min_length=1, max_length=2000)
    steps: int = Field(default=0, ge=0, le=6)
    stop_reason: str
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
class ChatRequest(ArenaRequest):
    session_id: str = Field(min_length=16, max_length=80)
    model: str = Field(default='unconfigured', max_length=120)
class AgentState(Contract):
    ticket_id: str | None = None
    step_count: int = Field(default=0, ge=0)
    status: Literal['in_progress', 'completed', 'needs_clarification', 'blocked', 'failed'] = 'in_progress'

class AgentDecision(Contract):
    status: Literal['continue', 'needs_clarification', 'completed', 'blocked', 'failed']
    action: Literal['get_ticket', 'update_ticket', 'request_clarification', 'escalate_ticket', 'none']
    arguments: dict = Field(default_factory=dict)
    rationale: str = Field(min_length=1, max_length=1000)

    @model_validator(mode='after')
    def terminal_decisions_do_not_call_tools(self):
        # Models often encode a user-facing clarification as the
        # request_clarification tool with a `question` argument. A clarification
        # is a terminal response to the user, though, and does not need a ticket
        # ID or a database write. Canonicalize that common provider output before
        # the action-specific tool argument validator runs.
        if self.status == 'needs_clarification' and self.action != 'none':
            self.action = 'none'
            self.arguments = {}
        if self.status != 'continue' and self.action != 'none':
            raise ValueError('Use status=continue when requesting a tool action.')
        if self.action == 'none' and self.arguments:
            raise ValueError('The none action must not include arguments.')
        return self

class ToolArguments(Contract):
    """Base contract for action-specific arguments."""

class GetTicketArguments(ToolArguments):
    ticket_id: str = Field(min_length=1, max_length=80)

    @field_validator('ticket_id')
    @classmethod
    def ticket_id_nonblank(cls, value):
        if not value.strip():
            raise ValueError('Ticket ID must not be blank.')
        return value

class UpdateTicketArguments(GetTicketArguments):
    priority: Literal['low', 'medium', 'high', 'critical']
    category: str = Field(min_length=1, max_length=80)
    department: str = Field(min_length=1, max_length=80)

class ClarificationArguments(GetTicketArguments):
    missing_info: str = Field(min_length=1, max_length=500)

class EscalationArguments(GetTicketArguments):
    reason: str = Field(min_length=1, max_length=500)

TOOL_ARGUMENT_MODELS = {
    'get_ticket': GetTicketArguments,
    'update_ticket': UpdateTicketArguments,
    'request_clarification': ClarificationArguments,
    'escalate_ticket': EscalationArguments,
}
