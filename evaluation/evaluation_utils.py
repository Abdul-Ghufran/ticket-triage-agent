def assess_case(case, result):
    """Compare an Arena result with the case's declared expectations."""
    expected = case['expected']
    calls = result.get('tool_calls') or []
    call_names = [call.get('tool') for call in calls]
    outcomes = [call.get('outcome') for call in calls]
    checks = {
        'status': result.get('status') == expected['status'],
        'stop_reason': result.get('stop_reason') == expected['stop_reason'],
        'required_tool_calls': (
            all(name in call_names for name in expected['required_tool_calls'])
            if 'required_tool_calls' in expected else None
        ),
        'forbidden_tool_calls': (
            not any(name in call_names for name in expected['forbidden_tool_calls'])
            if 'forbidden_tool_calls' in expected else None
        ),
        'required_tool_outcomes': (
            all(value in outcomes for value in expected['required_tool_outcomes'])
            if 'required_tool_outcomes' in expected else None
        ),
    }
    action_checks = ('required_tool_calls', 'forbidden_tool_calls', 'required_tool_outcomes')
    has_action_expectation = any(name in expected for name in action_checks)
    checks['action_selection'] = (
        all(checks[name] for name in action_checks if name in expected)
        if has_action_expectation else None
    )
    return {
        'passed': all(value for value in checks.values() if value is not None),
        'checks': checks,
        'failed_checks': [name for name, passed in checks.items() if passed is False],
    }


def summarize_run(result):
    metrics = result.get('metrics') or {}
    return {
        'status': result.get('status'),
        'stop_reason': result.get('stop_reason'),
        'steps': result.get('steps'),
        'final_response': result.get('final_response'),
        'tool_calls': result.get('tool_calls') or [],
        'metrics': metrics,
        'errors': result.get('errors') or [],
    }
