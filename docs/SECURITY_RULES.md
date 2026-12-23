# Security rules

These rules govern the portlab code base and its release process.

1. No secrets in code or history. API tokens, passwords, and private keys
   never appear in source files, tests, documentation, or Git history, in
   either the public repository or the private engine repository. A scan of
   the full history runs at every release (see RELEASE_CHECKLIST.md).
2. Tokens come from the environment only. Release tooling reads its PyPI
   token from an environment variable at run time. Tokens are project
   scoped, created for the upload, used once, and never written to disk,
   chat, or memory files.
3. No code execution from data. The library reads prices and portfolio data
   from CSV, Excel, and Parquet files. It does not evaluate expressions,
   load pickled objects, or run macros from user supplied files.
4. Network access is opt in. The core package makes no network calls. The
   optional data extra (yfinance, pandas-datareader) fetches public market
   data only, and only when the user calls it.
5. No telemetry. The library collects nothing about its users and sends
   nothing anywhere.
6. Dependencies are pinned by floor, audited at release. Every release runs
   pip-audit over the declared dependency set; a release with a known
   vulnerability in that set does not ship until the dependency floor is
   raised or the finding is documented as not reachable.
7. Guard files stay in place. Both repositories ignore .env files, key
   files, and .pypirc in .gitignore so a credential file cannot be
   committed by accident.
