# Local workflow

Start with the behavior the user wants. Trace one real input through the affected callers, implementation, tests and active documentation. Read the relevant [engineering rules](../CONTRIBUTING.md#engineering-rules) before choosing what to change.

- Inspect the working tree before editing. Preserve unrelated work and keep generated files under the control of their generators.
- Before a refactor, identify tests that describe the existing behavior. If a material case lacks coverage, capture it before changing the implementation.
- For a bug fix, reproduce the failure on the old path. When practical, run the same regression case after the fix. For a race, control event order with synchronization.
- If an assumption affects correctness or performance, use a small experiment that can distinguish the alternatives. Record its limits.
- Run the [affected validations](validation.md). Review the final diff, including untracked files, for accidental changes, secrets and missing documentation.
- Report what ran, what failed and what remains unverified. Keep local work separate from permission to commit, push, publish, merge or release.
