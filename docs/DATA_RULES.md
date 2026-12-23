# Data rules

What data portlab touches, and what never enters this repository.

1. Local only. portlab processes the user's own portfolio data on the
   user's machine. Nothing is uploaded, synced, or reported back.
2. Market data is public. The optional data extra downloads public price
   history from Yahoo Finance and similar public sources. No account
   credentials are involved.
3. No real client records in the public repository. Test fixtures in this
   repository are synthetic. Real account fills, balances, and holdings
   from any real portfolio are never committed here; they live only in the
   private engine repository and in private local data folders.
4. No personal data. The library has no concept of a user account, name,
   or contact detail, and stores none.
5. Example data is labelled. Every example, fixture, and validation table
   in this repository states whether its data is real market history or
   synthetic test data.
