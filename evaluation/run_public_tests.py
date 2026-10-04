"""Run the project's public TicketTriage regression cases against /arena/run."""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx

try:
    from .evaluation_utils import assess_case, summarize_run
except ImportError:
    from evaluation_utils import assess_case, summarize_run

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = 'https://i230576-agent.onrender.com'


def current_commit():
    try:
        return subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default=DEFAULT_URL, help='Service base URL')
    parser.add_argument('--results-file', default=str(ROOT / 'evaluation' / 'public_results.json'))
    parser.add_argument('--source-commit', default=None)
    args = parser.parse_args()
    cases = json.loads((ROOT / 'evaluation' / 'public_cases.json').read_text(encoding='utf-8'))
    base_url = args.url.rstrip('/')
    report = {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'service_url': base_url,
        'source_commit': args.source_commit or current_commit(),
        'service_checks': {},
        'cases': [],
    }

    with httpx.Client(timeout=httpx.Timeout(100.0, connect=20.0)) as client:
        for name, path in [('health', '/health'), ('manifest', '/arena/manifest'), ('models', '/models')]:
            try:
                response = client.get(base_url + path)
                response.raise_for_status()
                report['service_checks'][name] = {'passed': True, 'http_status': response.status_code, 'body': response.json()}
            except (httpx.HTTPError, ValueError) as exc:
                report['service_checks'][name] = {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}

        for case in cases:
            row = {'name': case['name'], 'category': case['category'], 'expected': case['expected']}
            try:
                response = client.post(base_url + '/arena/run', json=case['request'])
                response.raise_for_status()
                result = response.json()
                evaluation = assess_case(case, result)
                row.update({
                    'http_status': response.status_code,
                    'actual': summarize_run(result),
                    'evaluation': evaluation,
                })
                print(f"{'PASS' if evaluation['passed'] else 'FAIL'} {case['name']}")
            except (httpx.HTTPError, ValueError) as exc:
                row.update({'evaluation': {'passed': False, 'failed_checks': ['http_request']},
                            'error': f'{type(exc).__name__}: {exc}'})
                print(f"FAIL {case['name']} {type(exc).__name__}")
            report['cases'].append(row)

    service_passed = all(item['passed'] for item in report['service_checks'].values())
    report['summary'] = {
        'passed': sum(bool(row['evaluation']['passed']) for row in report['cases']),
        'total': len(report['cases']),
        'service_checks_passed': service_passed,
    }
    report_path = Path(args.results_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"{report['summary']['passed']}/{report['summary']['total']} cases passed. Report: {report_path}")
    return 0 if report['summary']['passed'] == report['summary']['total'] and service_passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
