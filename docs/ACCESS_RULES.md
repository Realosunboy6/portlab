# Access rules

Who can change what, for portlab and its release channels.

## GitHub

- Public repository: Realosunboy6/portlab. Write access: the owner only.
  Contributions arrive as issues or pull requests and are reviewed before
  merging.
- Private engine repository: Realosunboy6/free-portfolio-visualizer. It
  stays private permanently. It holds the development engine and the real
  validation fixtures; the public repository is a curated edition with its
  own history.
- All commits are authored as Ibrahim Oyeyinka. Automation acts under the
  owner's GitHub authorization through the official GitHub connector.

## PyPI

- The portlab project on PyPI is owned by the maintainer's account.
- Uploads use a project scoped token created for that upload. The token is
  supplied through the environment at run time, used once, and is not
  stored. Standing tokens from earlier releases are revoked once a release
  is verified live.

## Local environment

- Release builds run in the maintainer's environment. Build artifacts
  (wheel and sdist) are verified by SHA-256 hash against the uploaded
  files after every release.
- No other person or service has standing write access to the repositories
  or the PyPI project.
