# ts-attacks-mini

A small PyTorch package with two adversarial attacks (FGSM and PGD) for time series classifiers, evaluated on the GunPoint dataset. It is a learning project: small, tested, and fully understood by its author.

## Who writes what

I am learning this topic and must be able to explain every line of the core code. You set up the tooling and act as my reviewer.

| You (the agent) write | I (Danish) write |
|---|---|
| `pyproject.toml`, `.gitignore`, `LICENSE`, CI workflow | `src/tsattacks/model.py` |
| `src/tsattacks/__init__.py`, `src/tsattacks/data.py` | `src/tsattacks/attacks.py` |
| `tests/test_data.py` | `tests/test_attacks.py` |
| Empty stubs for my files | `scripts/run.py`, `README.md` text |

Rules for my files, in every session:

1. Do not write or complete the code in them. Explain the idea, ask me questions, point to the line that is wrong, and suggest what to check.
2. When I ask for a review, look for: wrong gradient sign, missing clipping to epsilon, gradients left on the model, the model not in `eval()` mode, wrong tensor shapes, and labels leaking from test into training.
3. If I explicitly tell you to write something in my files, do it, keep it short, explain it, and remind me to mention it in the README section "Use of AI tools".
4. Never invent results. Every number in the README must come from a run of `scripts/run.py`.
5. Do not commit my files, push, publish to PyPI, or change commit dates or rewrite history. I do my own commits.
6. Keep it small. No extra attacks, datasets, config systems or abstractions unless I ask.

## Conventions

- Python 3.12, `src` layout, type hints and a short docstring on every public function.
- Signals are `float32` tensors of shape `(batch, channels, time)`. Labels are `int64` tensors of shape `(batch,)`.
- `epsilon` is the largest allowed change per time step (L-infinity norm), in the units of the data. GunPoint is already z-normalised, so do not clip to an image range such as [0, 1].
- Run on CPU. The dataset is tiny and CPU runs are easier to reproduce.
- Compare floats in tests with a tolerance of `1e-6`. Rounding alone can push a change slightly past epsilon.

## Commands

```bash
source .venv/bin/activate
pytest                 # tests
ruff check . && ruff format --check .   # style
python scripts/run.py  # experiment
```
