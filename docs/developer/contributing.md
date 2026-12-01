# Contributing

Contributions are welcome. Before opening a pull request, please check existing issues and discussions for related work, describe the change and its motivation, and include tests or documentation updates where appropriate.

## Development setup

The project uses Pixi to manage development tasks. Create or activate the project environment, then run the test suite with:

```bash
pixi run -e cpu test
```

The `cpu` environment uses the Portable Computing Language (PoCL) OpenCL implementation, allowing the OpenCL code paths to be tested without a supported GPU.

## Tests and documentation

- Add or update tests under `test/` for behavior changes.
- Run the relevant tests before submitting a change.
- For documentation changes, build the site with `pixi run doc-build`.
- Keep examples consistent with the public API and current supported formats.

Please include a concise summary of the change and any relevant test results in the pull request.