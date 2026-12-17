# Choose validation by changed behavior

Run the narrowest relevant case first. Expand to other affected callers, families and platforms as the [engineering rules](../CONTRIBUTING.md#engineering-rules) require. Use the actual build directory in place of `build`.

| Change | Procedure |
|---|---|
| Agent guidance | Run `bash .agents/check.sh` from the repository root. Review the meaning of each link and any heading fragments separately. |
| C++ headers or dependency boundaries | Run `python3.11 scripts/check-include-boundaries.py`. Build the affected targets and exercise callers. |
| Linux distribution scripts | Run `bash scripts/check-linux-scripts.sh` and exercise the changed command. |
| Python tooling | Run `python3.11 -m py_compile` on changed modules and `python3.11 -m pytest -q` on the affected test paths. |
| Serving | Select the relevant registry, option and schema tests. For protocol changes, exercise the affected HTTP response or stream as described in the [serving guide](../docs/serving.md). |
| CUDA, memory or performance | Use the [Op qualification rules](../docs/maintainer/op-development.md) and [test guide](../tests/README.md). Test real allocation lifetimes on the affected device. Use the [benchmark guide](../bench/README.md) for performance claims. |

For a router change that affects options and model lifetimes, use a build with tests enabled.

```bash
cmake --build build -j --target ninfer_model_registry_test ninfer_serve_options_test
ctest --test-dir build --output-on-failure --no-tests=error -R '^ninfer_(model_registry|serve_options)_test$'
```

Inspect the test count and skips. A missing model, device or tool leaves the corresponding behavior unverified. Run `git diff --check` and `git diff --cached --check` before handoff.

## Optional Safe C++ trial

[Safe C++](https://github.com/safe-c-project/safe-c) is an alpha analyzer for a restricted C++ subset. If `safec++` is available, start with a host translation unit that uses the standard library and local headers. From the repository root, compare these diagnostics.

```bash
c++ -std=c++20 -Isrc -Iinclude -fsyntax-only src/serve/model_catalog.cpp
safec++ -std=c++20 -Isrc -Iinclude -fsyntax-only src/serve/model_catalog.cpp
```

If the normal compiler needs additional definitions or include paths, take them from the target's compile command and apply them to both runs. Separate unsupported constructs from reproducible lifetime errors. Do not weaken production code or mark it unsafe to silence a diagnostic.

This trial does not qualify CUDA kernels, asynchronous device lifetimes or Windows builds. Keep the normal build, host compilation checks and runtime tests. Require evidence of useful findings and reproducible builds before adding a mandatory gate.
