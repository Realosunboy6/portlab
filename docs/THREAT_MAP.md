# Threat map

portlab is a Python library, not a server. It has no logins, no admin
routes, no forms, and no stored user data, so the usual web entry points
do not exist. The realistic entry points are the four below.

## 1. Dependency supply chain

Risk: a compromised or vulnerable dependency ships to every user.
Rating: highest.
Controls: pip-audit over the declared dependency set at every release
(clean on 2026-12-22, 51 packages resolved); dependency floors raised when
a fix exists; the optional extras keep heavy dependencies (optimization
solvers, data fetchers) out of the core install.

## 2. Release token theft

Risk: a stolen PyPI token lets an attacker publish a malicious release.
Controls: tokens are project scoped, created per upload, used once, read
from the environment only, and never stored on disk or in the repository.
Old tokens are revoked after each verified release.

## 3. Private data leaking into the public repository

Risk: real portfolio records or licensed material are committed to the
public edition.
Controls: the public repository has its own fresh history; a license scrub
and a fixture review run before every release; real fills are structurally
absent because public tests use synthetic fixtures; a secrets scan of the
full history runs at release time.

## 4. Malicious data files

Risk: a crafted data file exploits a parser.
Controls: the library reads CSV, Excel, and Parquet through pandas and
does not load pickled objects or evaluate file contents as code. Users
should still treat data files from untrusted sources with the same care
as any downloaded file.

## Out of scope

Brokerage access, order placement, and account credentials are not part
of portlab. The library never asks for them and cannot use them.
