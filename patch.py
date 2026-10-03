import re

with open('app/agent.py', 'r') as f:
    c = f.read()

c = c.replace('from app.prompts import assemble_prompt', 'from app.prompts import assemble_prompt\nfrom langchain_core.messages import SystemMessage')

c = re.sub(
    r'        try:\n            started = perf_counter\(\)\n            decision: AgentDecision = llm.invoke\(messages\)\n            metrics.model_calls \+= 1\n            metrics.latency_ms \+= \(perf_counter\(\) - started\) \* 1000\n        except Exception as e:\n            errors.append\(\{"step": step, "error": f"Model error: \{str\(e\)\}"\}\)\n            stop_reason = \'internal_error\'\n            final_status = \'failed\'\n            final_response = "Model API failed."\n            break',
    '''        decision = None
        for repair_attempt in range(2):
            try:
                started = perf_counter()
                decision: AgentDecision = llm.invoke(messages)
                metrics.model_calls += 1
                metrics.latency_ms += (perf_counter() - started) * 1000
                break
            except ValidationError as e:
                errors.append({"step": step, "error": f"Schema error: {str(e)}"})
                messages.append(SystemMessage(content=f"Your previous output failed validation: {str(e)}. Please try again."))
                if repair_attempt == 1:
                    stop_reason = 'contract_error'
                    final_status = 'contract_error'
                    final_response = "Model repeatedly returned invalid schema."
            except Exception as e:
                errors.append({"step": step, "error": f"Model error: {str(e)}"})
                stop_reason = 'internal_error'
                final_status = 'failed'
                final_response = "Model API failed."
                break
        if not decision:
            break''',
    c,
    flags=re.DOTALL
)

c = c.replace(
    """        if fault_type == 'invalid_agent_decision' and not fault_injected:
            fault_injected = True
            decision.action = 'unknown_tool_forced'""",
    """        if fault_type == 'invalid_agent_decision' and not fault_injected:
            fault_injected = True
            events.append({"step": step, "event": "invalid_contract_injected"})
            stop_reason = 'contract_error'
            final_status = 'contract_error'
            final_response = "Simulated invalid contract fault."
            break"""
)

with open('app/agent.py', 'w') as f:
    f.write(c)
