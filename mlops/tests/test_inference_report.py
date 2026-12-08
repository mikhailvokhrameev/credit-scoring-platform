import json
import subprocess
import sys


def test_report_compares_accumulated_observations(tmp_path):
    path = tmp_path / "observations.jsonl"
    records = []
    for i in range(20):
        records.append({"timestamp": f"2026-01-{1 if i < 10 else 2:02}T00:00:00+00:00",
                        "model": {"registered_name": "model", "version": "1"}, "snapshot_id": "s",
                        "probability": 0.1 if i < 10 else 0.9,
                        "features": {"AMT_CREDIT": 10 if i < 10 else 100}})
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    result = subprocess.run([sys.executable, '-m', 'src.monitoring.inference_report', str(path),
                             '--split', '2026-01-02T00:00:00+00:00', '--model', 'model',
                             '--version', '1', '--snapshot', 's', '--features', 'AMT_CREDIT'],
                            capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report['reference']['count'] == report['current']['count'] == 10
    assert report['current']['prediction']['mean'] == 0.9
    assert report['drift']['AMT_CREDIT'] > 0.25
