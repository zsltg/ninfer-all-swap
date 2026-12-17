# A Philosophy of Software Design

John Ousterhout

- Design the interface around what the caller needs to decide. For example, a router needs the memory required on each GPU. The Engine can hide how each family calculates it.
- Keep a decision and its validation with the same owner. If a change to a weight layout requires edits to HTTP handlers, trace where the layout escaped its owner.
- Make the lifetime of a returned value clear. State which operation invalidates a view and which object must stay alive.
- Compare alternatives when a boundary is hard to reverse. Follow one real caller through success and failure for each design.
- Explain constraints that the code cannot express, such as why a buffer must outlive a stream operation.
