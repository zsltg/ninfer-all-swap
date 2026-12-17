# Designing Data-Intensive Applications

Martin Kleppmann

- Identify which state is authoritative and which state a cache can reconstruct. Describe what survives eviction, cancellation and restart.
- For a checkpoint, define the point at which readers can see it. Test interruption before publication and a read after publication.
- Include every input that changes reuse semantics in the cache identity. Test a near match that must miss as well as an exact hit.
- Distinguish a snapshot from permission to act. If another thread can change ownership, recheck it before committing a transition.
- Measure cache and storage behavior with realistic working sets. Report cold and warm runs separately and account for the OS page cache.
