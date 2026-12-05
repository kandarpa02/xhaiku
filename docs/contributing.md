---
title: Contributing
description: Contribute code or documentation to xhaiku.
---

# Contributing

Contributions are welcome. The repository is small, so the most useful first
step is to read the module you want to change and keep the public API stable.

## Development setup

```bash
git clone https://github.com/kandarpa02/xhaiku.git
cd xhaiku
python -m venv .venv
```

Activate the environment, then install the package and the documentation
dependencies:

=== "Windows"

    ```powershell
    .venv\Scripts\Activate.ps1
    python -m pip install -e .
    python -m pip install -r requirements-docs.txt
    python -m pip install -r requirements-dev.txt
    ```

=== "macOS / Linux"

    ```bash
    source .venv/bin/activate
    python -m pip install -e .
    python -m pip install -r requirements-docs.txt
    python -m pip install -r requirements-dev.txt
    ```

Run the test suite before opening a pull request:

```bash
python -m pytest tests -q
```

The repository does not currently include a lint configuration. If you add
behavior, add focused tests alongside it.

## Documentation workflow

The documentation source lives in `docs/`. The site is built with MkDocs and
the Material theme.

### Preview locally

```bash
mkdocs serve
```

Open <http://127.0.0.1:8000/>. The server reloads when files change.

### Build strictly

```bash
mkdocs build --strict
```

Strict mode turns warnings into errors, including broken internal links and
navigation entries that point to missing pages. Run this before opening a pull
request.

### Add a page

1. Create a Markdown file under `docs/`.
2. Add it to the `nav` section of `mkdocs.yml`.
3. Link to it from a relevant index page.
4. Run `mkdocs build --strict`.

### Style

- Use sentence case for headings.
- Prefer short paragraphs and tables for API contracts.
- Use fenced code blocks with a language identifier.
- Link to other documentation pages with relative paths, for example
  `../concepts/checkpoints.md`.
- Do not document APIs or behavior that is not in the source code.
- Call out limitations explicitly, such as `distributed_trainer` raising
  `NotImplementedError`.

## Code contributions

1. Fork the repository.
2. Create a branch: `git checkout -b feature/my-change`.
3. Make the change and keep it focused.
4. Update documentation if the public API changes.
5. Commit with a clear message.
6. Open a pull request.

Please avoid changing unrelated files or reformatting the whole repository in a
feature pull request.

## Documentation deployment

The site is deployed by `.github/workflows/deploy.yml` using GitHub Pages
deployment artifacts:

1. The workflow installs `requirements-docs.txt`.
2. It runs `mkdocs build --strict`.
3. It uploads the `site/` directory with `actions/upload-pages-artifact`.
4. It deploys with `actions/deploy-pages`.

The workflow runs on every push to `main` and can be started manually from the
Actions tab.

### One-time repository setting

In the repository, open **Settings → Pages** and set **Source** to **GitHub
Actions**. No `gh-pages` branch and no local deployment command are needed.

After Pages is enabled, the next push to `main` deploys automatically. If the
workflow ran before Pages was enabled, re-run the “Deploy documentation”
workflow from the Actions tab.

## License

By contributing, you agree that your contributions are licensed under the
repository's MIT License.
