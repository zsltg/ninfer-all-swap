# Release It!

Michael T. Nygard

- Define what happens when a request waits, disconnects, times out or fails after partial output. Never replay a stream that already published tokens.
- Budget queue capacity, GPU memory, pinned RAM and temporary load allocations. Name the owner that releases each reservation on failure.
- Keep slow work outside shared locks. Recheck state after a wait and wake blocked callers when the server stops.
- Distinguish a failed request from an unusable Engine. Exercise the next request after a failure to show whether recovery works.
- Record the operation, resource and elapsed time needed for diagnosis. Keep credentials and prompt content out of new diagnostic fields.
