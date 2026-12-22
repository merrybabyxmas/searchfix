# Contributing

Use Python 3.12 for local development. From a fresh checkout run

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test,engines]"
ruff check .
ruff format --check .
python -m pytest -q -m "not browser and not torch"
python -m build
python -m twine check --strict dist/*
```

Please include a failing example for a bug, plus tests for the fix. For a new provider include a small offline integration, stable IDs and a case for missing results. Check untouched queries and reversal. Use synthetic fixtures. Keep private queries, policies, saved HTML, credentials and customer data out of pull requests.

## Test groups

The core suite needs only SearchFix and pytest. Run it with
`python -m pytest -q -m "not integration and not torch and not browser"`.
Use `-m integration` for optional providers, scientific packages and documentation examples.
Install PyTorch and run `python -m pytest -q -m torch` for weight merging.
With all dependencies installed, `python -m pytest -q` runs every group.

## README demo

Run `python -m searchfix.demo --check` for the three stories. Regenerate the offline replay with `python -m searchfix.demo --export docs/demo.html`. See the [data notes](../docs/guide_eng.md#demo) for the optional Hub check.

## Browser regression checks

From the repository root, run the following commands.

```sh
python -m pip install ".[demo]" pytest playwright
python -m playwright install chromium
python -m pytest -q -m browser
```

The checks cover the live demo, offline replay and Studio on desktop and mobile. Studio also verifies saving, reloading and rolling back a correction.
