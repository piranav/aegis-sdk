# Contributing

Create a Python 3.11+ virtual environment and run these checks from the repository root.

```sh
python -m pip install -e '.[dev,openai-agents,claude-agent]'
ruff check .
ruff format --check .
python -m pytest -q
pip-audit --skip-editable
python -m build
```

The tests mock the gateway and require no model keys. Keep the base package importable without either agent framework. When updating a framework, exercise both input and output decisions, errors, confirmations, telemetry and inventory. Document the exact versions tested and any API changes.

## Plugin checks

The assistant scripts run independently of the Python distribution. Keep the runtime standard-library only. Both manifests, the hook configurations and the shared adapter code live under [plugins/aegis](plugins/aegis/README.md).

```sh
python -m pytest tests/test_plugin.py -q
python3 plugins/aegis/scripts/aegis.py status --tool claude-code
python3 plugins/aegis/scripts/aegis.py status --tool codex
```

Test with a separate assistant profile and a disposable organization before publishing. Confirm both hosts load the plugin, handle a denied call, enforce the selected outage mode and disconnect. Keep the version in both plugin manifests and the shared VERSION constant in sync.

In pull requests describe the affected runtime, steps to reproduce and tests run. Use synthetic transcripts and credentials. Report security issues [privately](SECURITY.md).
