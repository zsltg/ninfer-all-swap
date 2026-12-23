# Security policy

## Reporting a vulnerability

Report vulnerabilities privately on GitHub through
[Security -> Report a vulnerability](https://github.com/zsltg/ninfer-all-swap/security/advisories/new).
Do not open a public issue or pull request for a security problem.

Reports stay private until a fix is ready. If the problem is in upstream
[NInfer-all](https://github.com/iamwavecut/ninfer-all) rather than the
router and swapping layer of this fork, report it to upstream or note that in
the advisory so both repositories can coordinate a fix.

## Supported versions

Only the latest release on `master` receives fixes. Upgrade to the current
[release](https://github.com/zsltg/ninfer-all-swap/releases) before you report
a problem.

## Deployment scope

`ninfer-serve` is built for trusted local models and local or private-network
deployment. Do not expose `ninfer-serve` directly to the public internet
without authentication and a reverse proxy.
