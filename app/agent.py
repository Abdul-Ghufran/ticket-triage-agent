import json
import logging
import os
from time import perf_counter
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from app.models import ArenaResponse, AgentState, AgentDecision, ToolTrace, Metrics, TOOL_ARGUMENT_MODELS
from app.prompts import assemble_prompt
from langchain_core.messages import SystemMessage
from app.tools import execute_tool
from app.config import settings

log = logging.getLogger('agent')

MODEL_PRICES_PER_MILLION_TOKENS = {
    'openai/gpt-oss-20b': {'input': 0.075, 'output': 0.30},
    'openai/gpt-oss-120b': {'input': 0.15, 'output': 0.60},
}

# Route each selected model to its owning API. Do not infer the provider from
# one deployment-wide setting: chat requests may select models from different
# providers in the same deployment.
MODEL_PROVIDERS = {
    'gemini-3.8-flash': 'google',
    'claude-haiku-4-5-20251001': 'anthropic',
    'openai/gpt-oss-20b': 'groq',
    'openai/gpt-oss-120b': 'groq',
}

PROVIDER_KEYS = {
    'google': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'anthropic': 'ANTHROPIC_API_KEY',
    'groq': 'GROQ_API_KEY',
}

def get_llm(model_name: str):
    provider = MODEL_PROVIDERS.get(model_name)
    if provider is None:
        raise ValueError(f'Model is not configured: {model_name}')
    key_names = PROVIDER_KEYS[provider]
    if isinstance(key_names, str):
        key_names = (key_names,)
    if not any(os.getenv(name) for name in key_names):
        raise RuntimeError(f'{" or ".join(key_names)} is not configured for model {model_name}')

    if provider == 'google':
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError('Google model package is not installed in this deployment') from exc
        return ChatGoogleGenerativeAI(model=model_name, temperature=0).with_structured_output(AgentDecision)
    elif provider == 'anthropic':
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise RuntimeError('Anthropic model package is not installed in this deployment') from exc
        return ChatAnthropic(model=model_name, temperature=0).with_structured_output(AgentDecision)
    elif provider == 'groq':
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model_name,
            temperature=0,
            max_tokens=settings.max_output_tokens,
        ).with_structured_output(AgentDecision, include_raw=True)
    else:
        # Mock model for tests when unconfigured
        class MockLLM:
            def invoke(self, messages):
                return AgentDecision(status='failed', action='none', rationale='No model configured.')
        return MockLLM()

def _record_usage(raw_message, metrics: Metrics, model_name: str):
    usage = getattr(raw_message, 'usage_metadata', None) or {}
    if not usage:
        usage = getattr(raw_message, 'response_metadata', {}).get('token_usage', {})
    input_tokens = usage.get('input_tokens', usage.get('prompt_tokens'))
    output_tokens = usage.get('output_tokens', usage.get('completion_tokens'))
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        metrics.input_tokens = (metrics.input_tokens or 0) + input_tokens
        metrics.output_tokens = (metrics.output_tokens or 0) + output_tokens
        prices = MODEL_PRICES_PER_MILLION_TOKENS.get(model_name)
        if prices:
            run_cost = (input_tokens * prices['input'] + output_tokens * prices['output']) / 1_000_000
            metrics.estimated_cost_usd = (metrics.estimated_cost_usd or 0.0) + run_cost

def _parse_model_output(output, metrics: Metrics, model_name: str) -> AgentDecision:
    if isinstance(output, dict) and 'parsed' in output and 'raw' in output:
        raw_message = output.get('raw')
        if raw_message is not None:
            _record_usage(raw_message, metrics, model_name)
        parse_error = output.get('parsing_error')
        if parse_error is not None:
            raise OutputParserException(str(parse_error))
        output = output.get('parsed')
    if output is None:
        raise OutputParserException('The model did not return a structured decision.')
    return output if isinstance(output, AgentDecision) else AgentDecision.model_validate(output)

def _sparse_ticket_clarification(ticket) -> str | None:
    """Return a user-facing clarification when a retrieved issue has no detail."""
    if not isinstance(ticket, dict):
        return None
    description = ticket.get('description')
    if not isinstance(description, str):
        return None
    normalized = ' '.join(description.casefold().strip().rstrip('.!?').split())
    vague_phrases = {
        'it does not work', "it doesn't work", 'does not work', "doesn't work",
        'not working', 'broken', 'help', 'issue', 'problem',
    }
    if len(normalized) > 20 and normalized not in vague_phrases:
        return None
    subject = ticket.get('subject') or ticket.get('id') or 'This ticket'
    return (
        f"{subject} does not describe the issue in enough detail. Please provide "
        "what you were trying to do, what happened instead, steps to reproduce "
        "it, and any error message or affected device/app."
    )

async def run_agent(request, history, model):
    state = AgentState()
    observations = []
    tool_calls = []
    events = []
    metrics = Metrics()
    
    llm = get_llm(model)
    max_steps = request.arena_config.max_steps
    fault_type = request.arena_config.fault.type
    fault_injected = False
    
    stop_reason = 'budget_exceeded'
    final_status = 'failed'
    final_response = "Maximum steps reached."
    errors = []

    for step in range(1, max_steps + 1):
        state.step_count = step
        messages = assemble_prompt(request.task, request.external_context, history, state.model_dump(), observations)
        
        decision = None
        for repair_attempt in range(2):
            try:
                started = perf_counter()
                metrics.model_calls += 1
                raw_decision = llm.invoke(messages)
                decision = _parse_model_output(raw_decision, metrics, model)
                if decision.action != 'none':
                    argument_model = TOOL_ARGUMENT_MODELS[decision.action]
                    decision.arguments = argument_model.model_validate(decision.arguments).model_dump()
                metrics.latency_ms += (perf_counter() - started) * 1000
                break
            except (ValidationError, OutputParserException) as e:
                decision = None
                errors.append({"step": step, "error": f"Schema error: {str(e)}"})
                messages.append(SystemMessage(content=f"Your previous decision failed validation: {str(e)}. Return a corrected AgentDecision."))
                if repair_attempt == 1:
                    stop_reason = 'contract_error'
                    final_status = 'contract_error'
                    final_response = "Model repeatedly returned invalid schema."
            except Exception as e:
                # Keep provider details in server logs for diagnosis. API
                # messages can contain request metadata, so don't return the
                # raw exception text to a browser client.
                log.exception('Model API call failed (provider=%s, model=%s)', MODEL_PROVIDERS.get(model), model)
                errors.append({"step": step, "error": f"Model API call failed for {model}. Check server logs and provider credentials."})
                stop_reason = 'internal_error'
                final_status = 'failed'
                final_response = f"Could not call {model}. Check that its provider API key is configured and valid."
                break
        if not decision:
            break

        state.status = 'in_progress' if decision.status == 'continue' else decision.status
        if decision.action != 'none':
            state.ticket_id = decision.arguments.get('ticket_id', state.ticket_id)
            
        # Inject invalid decision fault
        if fault_type == 'invalid_agent_decision' and not fault_injected:
            fault_injected = True
            events.append({"step": step, "event": "invalid_contract_injected"})
            stop_reason = 'contract_error'
            final_status = 'contract_error'
            final_response = "Simulated invalid contract fault."
            break

        if decision.status in ['completed', 'needs_clarification', 'blocked', 'failed']:
            final_status = decision.status
            if decision.status == 'blocked':
                stop_reason = 'autonomy_violation'
                events.append({"step": step, "event": "blocked_action"})
            else:
                stop_reason = 'goal_completed' if decision.status == 'completed' else decision.status
            final_response = decision.rationale
            break
            
        if decision.action == 'none':
            continue

        # Execute tool with bounded retry
        outcome = 'exception'
        tool_res = None
        latency = 0
        clarification_response = None
        
        for attempt in range(1, settings.max_tool_retries + 2):
            tool_start = perf_counter()
            current_fault = fault_type if not fault_injected else 'none'
            
            outcome, tool_res = await execute_tool(decision.action, decision.arguments, current_fault)
            latency = (perf_counter() - tool_start) * 1000
            
            trace = ToolTrace(step=step, tool=decision.action, attempt=attempt, outcome=outcome, latency_ms=latency)
            tool_calls.append(trace)
            
            if current_fault in ['tool_timeout', 'malformed_tool_output']:
                fault_injected = True
                
            if outcome == 'success':
                observations.append(f"Action {decision.action} succeeded: {tool_res}")
                if decision.action == 'get_ticket':
                    clarification_response = _sparse_ticket_clarification(tool_res)
                break
            else:
                observations.append(f"Action {decision.action} failed on attempt {attempt}: {outcome} - {tool_res}")
                if attempt > settings.max_tool_retries:
                    break

        if outcome != 'success':
            final_status = 'tool_error'
            stop_reason = 'dependency_failure'
            final_response = f"Failed to execute {decision.action} after {settings.max_tool_retries} retries."
            errors.append({"step": step, "error": f"Tool failure: {tool_res}"})
            break
        if clarification_response:
            final_status = 'needs_clarification'
            stop_reason = 'needs_clarification'
            final_response = clarification_response
            events.append({"step": step, "event": "sparse_ticket_requires_clarification"})
            break

    return ArenaResponse(
        request_id=request.request_id,
        status=final_status,
        final_response=final_response,
        steps=state.step_count,
        stop_reason=stop_reason,
        tool_calls=tool_calls,
        errors=errors,
        events=events,
        metrics=metrics
    )
