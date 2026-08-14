# Yoda package tests

Pytest collects `test_*.py` here. **Do not add `__init__.py`** — a package named `yoda` under `tests/` can confuse imports with the real [`yoda/`](../../yoda) package when pytest adjusts `sys.path`.

The repo root stays on `PYTHONPATH` via [`pytest.ini`](../../pytest.ini) (`pythonpath = .`).

```bash
pytest tests/yoda/ -q
```
