"""Compare two configured models on one fixed set of public regression cases."""
import argparse
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

try:
    from .evaluation_utils import assess_case, summarize_run
except ImportError:
    from evaluation_utils import assess_case, summarize_run

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = 'https://i230576-agent.onrender.com'
DEFAULT_MODELS = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']
RESPONSE_FIELDS = {'status', 'final_response', 'steps', 'stop_reason', 'tool_calls', 'errors', 'metrics'}


def current_commit():
    try:
        return subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize_model(rows):
    total = len(rows)
    successful = sum(row['evaluation']['passed'] for row in rows)
    valid = sum(row['structured_output_valid'] for row in rows)
    action_rows = [row for row in rows if row['evaluation']['checks']['required_tool_calls'] is not None]
    action_passes = sum(row['evaluation']['checks']['action_selection'] for row in action_rows)
    latencies = [row['actual']['metrics'].get('latency_ms') for row in rows if row.get('actual') and row['actual']['metrics'].get('latency_ms') is not None]
    input_values = [row['actual']['metrics'].get('input_tokens') for row in rows if row.get('actual') and row['actual']['metrics'].get('input_tokens') is not None]
    output_values = [row['actual']['metrics'].get('output_tokens') for row in rows if row.get('actual') and row['actual']['metrics'].get('output_tokens') is not None]
    cost_values = [row['actual']['metrics'].get('estimated_cost_usd') for row in rows if row.get('actual') and row['actual']['metrics'].get('estimated_cost_usd') is not None]
    return {
        'task_success': {'passed': successful, 'total': total, 'rate': successful / total if total else None},
        'structured_output_validity': {'passed': valid, 'total': total, 'rate': valid / total if total else None},
        'action_selection': {'passed': action_passes, 'total': len(action_rows), 'rate': action_passes / len(action_rows) if action_rows else None},
        'average_latency_ms': sum(latencies) / len(latencies) if latencies else None,
        'input_tokens_total': sum(input_values) if input_values else None,
        'output_tokens_total': sum(output_values) if output_values else None,
        'token_usage_runs': len(input_values),
        'estimated_cost_usd_total': sum(cost_values) if cost_values else None,
        'cost_runs': len(cost_values),
    }


def markdown_report(report):
    lines = [
        '# TicketTriage Model Experiment',
        '',
        f"- Captured (UTC): {report['captured_at_utc']}",
        f"- Service: {report['service_url']}",
        f"- Source commit: `{report.get('source_commit') or 'not recorded'}`",
        f"- Fixed cases per model: {len(report['cases'])}",
        '- API path: `/chat`; each case uses a fresh session and read-only or synthetic inputs.',
        '- Token prices used for cost estimates: [Groq GPT-OSS 20B](https://console.groq.com/docs/model/openai/gpt-oss-20b) and [Groq GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b).',
        '',
        '| Model | Task success | Structured validity | Action selection | Avg latency (ms) | Input tokens | Output tokens | Estimated cost (USD) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for model, data in report['models'].items():
        summary = data['summary']
        lines.append(
            f"| `{model}` | {summary['task_success']['passed']}/{summary['task_success']['total']} "
            f"| {summary['structured_output_validity']['passed']}/{summary['structured_output_validity']['total']} "
            f"| {summary['action_selection']['passed']}/{summary['action_selection']['total']} "
            f"| {summary['average_latency_ms'] if summary['average_latency_ms'] is not None else 'n/a'} "
            f"| {summary['input_tokens_total'] if summary['input_tokens_total'] is not None else 'n/a'} "
            f"| {summary['output_tokens_total'] if summary['output_tokens_total'] is not None else 'n/a'} "
            f"| {summary['estimated_cost_usd_total'] if summary['estimated_cost_usd_total'] is not None else 'n/a'} |"
        )
    lines.extend(['', '## Per-case outcomes', '', '| Model | Case | Passed | Status | Stop reason | Tool calls | Latency (ms) | Cost (USD) |', '|---|---|---:|---|---|---|---:|---:|'])
    for model, data in report['models'].items():
        for row in data['runs']:
            actual = row.get('actual', {})
            metrics = actual.get('metrics', {})
            tools = ', '.join(call.get('tool', '?') for call in actual.get('tool_calls', [])) or '-'
            lines.append(
                f"| `{model}` | {row['name']} | {'yes' if row['evaluation']['passed'] else 'no'} "
                f"| {actual.get('status', 'request error')} | {actual.get('stop_reason', '-')} "
                f"| {tools} | {metrics.get('latency_ms', 'n/a')} | {metrics.get('estimated_cost_usd', 'n/a')} |"
            )
    lines.extend([
        '',
        'Cost is estimated from provider-reported input/output token usage and the linked published per-million-token rates captured at evaluation time. It is an estimate; provider billing may differ due to caching, rounding, or rate changes.',
        '',
    ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default=DEFAULT_URL, help='Service base URL')
    parser.add_argument('--models', nargs=2, default=DEFAULT_MODELS)
    parser.add_argument('--source-commit', default=None)
    parser.add_argument('--json-report', default=str(ROOT / 'evaluation' / 'model_experiment_results.json'))
    parser.add_argument('--markdown-report', default=str(ROOT / 'evaluation' / 'model_experiment_results.md'))
    parser.add_argument('--public-report', default=str(ROOT / 'evaluation' / 'public_results.json'))
    args = parser.parse_args()
    cases = json.loads((ROOT / 'evaluation' / 'public_cases.json').read_text(encoding='utf-8'))
    base_url = args.url.rstrip('/')
    report = {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'service_url': base_url,
        'source_commit': args.source_commit or current_commit(),
        'case_count': len(cases),
        'models': {},
    }

    with httpx.Client(timeout=httpx.Timeout(100.0, connect=20.0)) as client:
        available = client.get(base_url + '/models')
        available.raise_for_status()
        enabled_models = available.json().get('models', [])
        for model in args.models:
            if model not in enabled_models:
                raise SystemExit(f"Model {model} is not enabled by {base_url}/models")
            runs = []
            for case in cases:
                payload = dict(case['request'])
                payload.update({'model': model, 'session_id': f"eval-{uuid.uuid4().hex}"})
                row = {'name': case['name'], 'category': case['category']}
                try:
                    response = client.post(base_url + '/chat', json=payload)
                    response.raise_for_status()
                    result = response.json()
                    row['structured_output_valid'] = RESPONSE_FIELDS.issubset(result.keys())
                    row['actual'] = summarize_run(result)
                    row['evaluation'] = assess_case(case, result)
                    row['evaluation']['passed'] = row['evaluation']['passed'] and row['structured_output_valid']
                    row['evaluation']['checks']['structured_response'] = row['structured_output_valid']
                    if not row['structured_output_valid']:
                        row['evaluation']['failed_checks'].append('structured_response')
                except (httpx.HTTPError, ValueError) as exc:
                    row['structured_output_valid'] = False
                    row['evaluation'] = {
                        'passed': False,
                        'checks': {'structured_response': False, 'action_selection': False},
                        'failed_checks': ['http_request'],
                    }
                    row['error'] = f'{type(exc).__name__}: {exc}'
                runs.append(row)
                print(f"{'PASS' if row['evaluation']['passed'] else 'FAIL'} {model} / {case['name']}")
            report['models'][model] = {'summary': summarize_model(runs), 'runs': runs}

    json_path = Path(args.json_report)
    markdown_path = Path(args.markdown_report)
    public_path = Path(args.public_report)
    for path in (json_path, markdown_path, public_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    markdown_path.write_text(markdown_report(report), encoding='utf-8')

    default_data = report['models'].get('openai/gpt-oss-120b') or next(iter(report['models'].values()))
    public_report = {
        'captured_at_utc': report['captured_at_utc'],
        'service_url': report['service_url'],
        'source_commit': report['source_commit'],
        'model': next((name for name, data in report['models'].items() if data is default_data), None),
        'endpoint': '/chat',
        'summary': {
            'passed': default_data['summary']['task_success']['passed'],
            'total': default_data['summary']['task_success']['total'],
        },
        'cases': default_data['runs'],
    }
    public_path.write_text(json.dumps(public_report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Reports written: {json_path}, {markdown_path}, {public_path}")
    return 0 if all(data['summary']['task_success']['passed'] == data['summary']['task_success']['total'] for data in report['models'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
