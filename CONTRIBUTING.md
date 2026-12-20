# Contributing to VisionAssist

Thanks for contributing! This guide keeps collaboration consistent across the Flutter app and the FastAPI backend.

## Workflow

1. Pick an issue and make sure it is assigned to you.
2. Branch from the latest `main`. **Never push directly to `main`.**
3. Make focused changes: one issue per branch and one pull request per issue.
4. Run the checks below, then open a pull request into `main`.

## Branch Naming

| Type | Pattern | Example |
| --- | --- | --- |
| Feature | `feat/<scope>-<short-description>` | `feat/ui-action-buttons` |
| Bug fix | `fix/<scope>-<short-description>` | `fix/api-timeout-handling` |
| Documentation | `docs/<short-description>` | `docs/contributing-guide` |

Use lowercase and hyphens. Keep the scope short (for example `ui`, `models`, `api`, `router`).

## Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/), matching the existing history:

```text
<type>(<optional scope>): <short imperative summary>
```

Types in use:

- `feat(...)`: new functionality
- `fix(...)`: bug fix
- `chore(...)`: tooling, dependencies, housekeeping
- `docs:` / `docs(...)`: documentation only
- `test(...)`, `refactor(...)`: as needed

Examples:

```text
feat(frontend): add accessible screen scaffold and section card
fix(api): sanitize VLM error messages
chore(frontend): remove Gradle wrapper backup file
docs: update README and API contract
```

## Testing Before You Open a PR

Run the checks for the part of the repo you changed.

**Frontend** (from `frontend/vision_assist_app`):

```bash
flutter analyze
flutter test
```

**Backend** (from `backend`, with the virtual environment activated):

```bash
python -m pytest -v
```

Do not open a PR with failing analysis or tests. If a check does not apply, mark it N/A in the PR template.

The [CI workflow](.github/workflows/ci.yml) runs the same checks on every pull request and on pushes to `main`: `flutter analyze` and `flutter test` with Flutter 3.50.3, and `python -m pytest -v` on Python 3.11 with the locked backend dependencies. A PR should not be merged while CI is failing.

## Backend Dependencies

- `backend/requirements.txt` lists the direct dependencies and their allowed version ranges. Edit this file to add or upgrade a dependency.
- `backend/requirements.lock` pins every package, including transitive ones, to the exact versions the Docker image and CI install (Linux x86_64, Python 3.11, CPU-only PyTorch). Do not edit it by hand.

After changing `requirements.txt`, regenerate the lock from the repository root, in the same base image as the backend `Dockerfile`:

```bash
docker run --rm -v "$PWD/backend:/src" -w /src python:3.11-slim-bookworm \
    sh scripts/update_requirements_lock.sh
```

In PowerShell, use `${PWD}` instead of `$PWD` and put the command on one line. Commit `requirements.txt` and `requirements.lock` together, and mention notable version changes from the lock diff in the PR description.

The lock is Linux-specific (it pins, for example, `uvloop`, which does not support Windows). For a local virtual environment on Windows or macOS, keep installing from `requirements.txt` as described in the README.

The backend is designed to run as a **single Uvicorn worker**: each worker loads its own copy of every model and enforces `MAX_CONCURRENT_ANALYSES` independently. The Docker image pins `--workers 1`, and the app logs a warning at startup when `WEB_CONCURRENCY` requests more than one worker. Scale throughput with `MAX_CONCURRENT_ANALYSES` instead of adding workers.

## Pull Requests

- Fill in every section of the PR template.
- Link the issue with a closing keyword, for example `Closes #10`.
- Explain what changed and why. Add screenshots for UI changes.
- If your PR depends on another open PR or issue, say so in the description.
- Do not commit secrets, `.env` files, model weights (`*.pt`), or generated outputs.
- Request a review from a teammate and address feedback with follow-up commits.
