# Release checklist

Every portlab release passes each item before upload. The checklist is the
proof the protections in the other four documents were actually applied.

## Code and tests

- [ ] Full test suite passes in the staged public tree.
- [ ] New modules carry their own tests, including edge cases.
- [ ] Validation figures are unchanged, or a change is explained in
      VALIDATION.md.

## Security pass

- [ ] Secrets scan over the full Git history of the public tree: no key,
      credential, token, or .env material in any revision.
- [ ] pip-audit over the declared dependency set (core plus extras):
      no known vulnerabilities, or each finding documented as not
      reachable with the floor raised.
- [ ] License scrub: no institution licensed material in the public tree;
      the only license shipped is the project MIT license.
- [ ] Fixture review: public tests use synthetic fixtures only; no real
      account data anywhere in the tree.
- [ ] .gitignore still guards .env files, key files, and .pypirc.

## Build and upload

- [ ] Wheel and sdist built from a directory outside the project tree.
- [ ] SHA-256 hashes of both artifacts recorded before upload.
- [ ] Fresh project scoped PyPI token created for this upload, supplied
      through the environment, used once.
- [ ] After upload, the live PyPI page is checked and its file hashes
      match the local artifacts.
- [ ] Previous release tokens revoked.

## Record

- [ ] Version, hashes, test counts, and audit results written into the
      release record in the project workspace.
- [ ] GitHub push approved by the maintainer for this release.
