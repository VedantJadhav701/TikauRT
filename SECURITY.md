# Security

Please do not open a public issue for a security problem. Use **Security > Report a vulnerability** on this repository's page; only the maintainer sees it.

Interesting are above all: a model file, a saved chat or a JSON schema that makes the engine read or write outside its memory, and a way for another app to
get at a user's chats.

Good to know:

- Model files are read by C++ code. Only load files you trust, and give `ModelDownload` the right checksum.
- Chats are in the app's private storage, not encrypted beyond what Android does.
- What a model says is not checked. Do not run it as code or trust it as a fact.

There is no release yet. Fixes go into the `main` branch.
