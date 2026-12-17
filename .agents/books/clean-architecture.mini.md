# Clean Architecture

Robert C. Martin

- Trace a request from the protocol to the public Engine. Keep transport fields and error translation at the serving boundary.
- Keep model mathematics in the model and its Ops. Share physical primitives through Core. Keep mutable execution state in the Program that owns it.
- Pass the facts a caller needs across a boundary. Avoid exposing a private allocator or a CUDA handle to answer a policy question.
- Use the existing service factory to test router policy with controlled loads and failures. Exercise real Engine binding and CUDA execution separately.
- If an include crosses a boundary, fix the dependency at its source. Use the repository's include rules to catch regressions.
