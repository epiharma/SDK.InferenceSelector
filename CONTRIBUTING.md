# Contributing

Use Python 3.11 or newer. Install the optional classifier and YAML extras to exercise every backend.

```bash
python -m pip install -e ".[dev,ml,yaml]"
python -m pytest
python -m pytest --cov=inference_selector --cov-report=term-missing
python -m ruff check .
python -m mypy src/inference_selector
python -m build
```

Use synthetic profiles and prompts in tests. Tests should stay offline and avoid provider credentials. Document changes to thresholds, pricing, and public schemas. Use SemVer for releases and keep the module version synchronized with project metadata.

Smoke-test the built wheel in a separate virtual environment outside the source checkout. Verify `inference-selector --version` and a route against the example catalog. Review the [naming findings](docs/naming.md) before publishing.
