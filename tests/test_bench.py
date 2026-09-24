import json

from server.metrics.bench import collect, percentile


def test_percentiles():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50.5
    assert round(percentile(values, 90), 1) == 90.1
    assert percentile([42.0], 90) == 42.0


def test_collect_reads_jsonl(tmp_path):
    lines = [{"turn_id": i, "stages": {"stt_final": 80 + i, "llm_first_token": 200 + i}} for i in range(3)]
    (tmp_path / "run.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    stages = collect(tmp_path)
    assert stages["stt_final"] == [80.0, 81.0, 82.0]
    assert len(stages["llm_first_token"]) == 3
