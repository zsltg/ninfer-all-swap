# Clean Code

Robert C. Martin

- Name the quantity and its unit. Distinguish tokens from pages, bytes from MiB, and device indices from ranks.
- Separate a calculation from the operation that commits its result. Make lock ownership and error paths visible at the call site.
- Use the project's resource owners for allocations, leases and handles. Account for work that the GPU can still execute after a host function returns.
- Keep a test focused on one observable result. Use named cases for related boundaries and report the input that failed.
- Keep a fused kernel intact when its layout and synchronization depend on that structure. Explain the invariant and measure any proposed change.
