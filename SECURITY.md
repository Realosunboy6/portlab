# Security policy for portlab

## Supported versions

Only the latest release on PyPI receives security fixes. Older releases are
not patched; upgrade to the current version.

## Reporting a vulnerability

Email the maintainer, Ibrahim Oyeyinka, through the contact listed on the
GitHub profile for Realosunboy6. Do not open a public issue for a security
problem. Reports are acknowledged within 7 days. A fix is released as a new
version on PyPI, and the report is credited in the release notes unless the
reporter asks otherwise.

## The five documents

portlab is maintained under five written documents, adapted from standard
pre-launch practice for software that handles financial data:

1. Security rules: docs/SECURITY_RULES.md
2. Access rules: docs/ACCESS_RULES.md
3. Data rules: docs/DATA_RULES.md
4. Threat map: docs/THREAT_MAP.md
5. Release checklist: docs/RELEASE_CHECKLIST.md

## Current standing (2026-12-22)

- Secrets scan on 2026-12-22: the private engine's full Git history (40
  revisions) and the public tree's files and local revisions are clean. No
  tracked key, credential, or .env files, and no token or private key
  patterns found.
- Dependency audit (pip-audit) of the declared dependency set in
  pyproject.toml, core plus all extras, freshly resolved (51 packages):
  no known vulnerabilities.
