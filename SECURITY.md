# Security policy

## What matters here

neoncoder reads GGUF model files, which can come from anyone, and
`neoncoder serve` answers HTTP requests. The most important bugs are:

- A crafted GGUF file that makes the loader read or write out of bounds,
  hang, or allocate unbounded memory. The loader is meant to reject every
  malformed file with an error message (`tests/test_gguf.c` fuzzes it).
- A request to `neoncoder serve` that crashes it or reaches it from a web
  page. The server binds to 127.0.0.1 and rejects non-local `Host` headers by
  default; `--host 0.0.0.0` is for trusted networks only.

## Reporting

Please **don't** open a public issue for a security problem. Use GitHub's
private vulnerability reporting (the repository's **Security** tab, then
"Report a vulnerability"), or contact the maintainer through
https://github.com/Kadasiddha.

Include the affected version (`./neoncoder --version`), the platform, and a
minimal file or request that reproduces it. You'll get an acknowledgement
within a week, and credit in the release notes once a fix is out, unless you
prefer to stay anonymous.

## Supported versions

Only the latest release and `main` receive fixes.
