# Security Policy

## Reporting a Vulnerability

Please do **not** publish passwords, access tokens, API keys, private credentials or sensitive vulnerability details in
public GitHub issues, pull requests or project chats.

If you discover a security issue in this repository or its dependencies, please report it privately through GitHub's
**Private vulnerability reporting** feature under the repository's **Security** tab (`Security -> Report a vulnerability`)
when enabled by the repository owner.

## Safe Repository Practices for Contributors

- Never commit `.env` files, personal tokens, SSH/TLS keys or dataset-portal credentials.
- Use only the documented, public dataset download paths in `src/conformalts/datasets.py` or local CSV uploads in Colab.
- Never copy unverified third-party binaries or credentials into notebooks or pull requests.
