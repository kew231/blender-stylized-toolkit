# Security and privacy policy

[한국어](SECURITY.ko.md)

This is a public, source-only toolkit. Never publish private project assets, personal contact details, local home paths, credentials, API keys, or screenshots/logs containing account information.

## Report a security issue
Use the repository's private vulnerability reporting feature if enabled. If unavailable, do not post credentials or personal details in public issues. Contact the repository owner through a private channel first. Include reproduction steps with synthetic data.

## Local checks
Before committing, stage only the intended source files and run:

```sh
python tools/privacy_check.py --local-details
```

The gate checks Git index blobs, not unstaged changes. It rejects known private-file types, binary files, oversized files and selected credential/email/path patterns. CI logs contain categories and counts, not matched values or filenames. This is a limited heuristic: it does not scan arbitrary personal data, all token formats or historical Git objects. The GitHub-native secret scanning and push protection controls must be enabled separately in repository settings. Do not bypass them.

## Account identity and history
Use GitHub's private commit email option and configure local Git to use the GitHub-provided noreply address. Enable blocking command-line pushes that expose the private email. Commit metadata is public in public repositories. Changing future email settings does not remove prior commits. Do not rewrite shared history without a backup and coordination.

## CI and artifacts
Workflows use read-only contents permissions and avoid persisting checkout credentials. Only explicitly named, generated test assets are uploaded from clean test scenes. Never put real user projects, credentials or production assets in test output. Review Actions logs and artifacts before sharing links.

## Scope
This policy and the source gate reduce accidental exposure; they do not certify security or change account-level privacy settings, repository visibility or server-side protection rules.
