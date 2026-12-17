# Refactoring

Martin Fowler

- Identify the behavior that must survive the change. Include failure responses, event order, resource release and numerical boundaries where they apply.
- If behavior is unclear, record it with a focused test before moving the code. For arithmetic, use the independent oracle required by the Op contract.
- Move the decision to the object that owns its inputs and lifetime. Update callers and remove obsolete paths in the same change.
- Use small steps that build and run. Keep deliberate behavior changes visible so that reviewers can distinguish them from code movement.
- Stop once the change resolves the problem. Avoid abstractions for model families or hardware that the product does not support.
