import json
import subprocess
import sys
from pathlib import Path

import pytest

from inference_selector import ModelRegistryError, load_models
from inference_selector.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_model_registry(tmp_path):
    models = load_models(EXAMPLES / "models.json")
    assert len(models) == 4
    broken = tmp_path / "bad.json"
    broken.write_text('[{"id": "test", "provider": "p", "cost_index": -1}]', encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="Invalid model profiles"):
        load_models(broken)
    with pytest.raises(ModelRegistryError, match="Unable to read"):
        load_models(tmp_path / "missing.json")
    with pytest.raises(ModelRegistryError, match="must use"):
        load_models(tmp_path / "wrong.txt")


def test_optional_yaml_and_safe_loader(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "catalog.yaml"
    source.write_text(
        "- id: demo\n  provider: synthetic\n  capability_score: 0.8\n", encoding="utf-8"
    )
    assert load_models(source)[0].id == "demo"
    source.write_text("- !!python/name:builtins.print ''\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="Invalid YAML"):
        load_models(source)


def test_cli_route_classify_and_benchmark(capsys):
    models = str(EXAMPLES / "models.json")
    assert main(["validate-models", "--models", models]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 4
    assert main(["classify", "--prompt", "Przetłumacz akapit"]) == 0
    assert json.loads(capsys.readouterr().out)["task"]["task_types"] == ["translation"]
    assert main(["route", "--models", models, "--prompt", "Investigate a race condition"]) == 0
    assert json.loads(capsys.readouterr().out)["model_id"] == "demo-high"
    assert main(["benchmark", "--iterations", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "synthetic_routing_only"
    assert report["routes"] == report["constraint_passes"] == report["expected_type_matches"] == 20
    assert report["consistent_cases"] == report["cases"] == 10
    assert main(["benchmark", "--iterations", "0"]) == 2
    assert "iterations" in json.loads(capsys.readouterr().err)["error"]
    assert main(["route", "--models", models, "--prompt", "Question", "--max-budget", "1"]) == 2
    assert "Invalid input" in json.loads(capsys.readouterr().err)["error"]
    assert (
        main(
            [
                "route",
                "--models",
                models,
                "--prompt",
                "Question",
                "--max-budget",
                "0",
                "--cost-unit",
                "index",
            ]
        )
        == 3
    )
    assert json.loads(capsys.readouterr().err)["rejected_candidates"]


def test_cli_process_and_persistent_feedback(tmp_path):
    path = str(tmp_path / "route.sqlite3")

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "inference_selector", *args],
            check=False,
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )

    version = cli("--version")
    assert version.returncode == 0 and version.stdout.strip() == "inference-selector 0.1.0"
    selected = cli(
        "route",
        "--prompt",
        "Translate this sentence",
        "--models",
        str(EXAMPLES / "models.json"),
        "--db",
        path,
    )
    assert selected.returncode == 0, selected.stderr
    decision_id = json.loads(selected.stdout)["decision_id"]
    stored = cli(
        "feedback",
        "--db",
        path,
        "--decision-id",
        decision_id,
        "--success",
        "--actual-cost",
        "1",
        "--latency-ms",
        "350",
    )
    assert stored.returncode == 0, stored.stderr
    assert json.loads(stored.stdout)["recorded"]
    report = cli("feedback", "--db", path, "--report")
    assert json.loads(report.stdout)["cohorts"][0]["samples"] == 1
    assert cli("feedback", "--db", path, "--decision-id", decision_id).returncode == 2
    assert cli("feedback", "--db", path, "--report", "--success").returncode == 2
