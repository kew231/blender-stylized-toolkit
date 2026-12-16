# Source privacy tools

[한국어](README.ko.md) · [Toolkit](../README.md)

Run `python tools/privacy_check.py` from the repository root after staging intended source. Use `--local-details` only on a trusted local terminal to view flagged paths. The script inspects Git index blobs and reports configured private-file, credential, email and path patterns. Public CI reports categories and counts without matched values or paths. It is a heuristic, not complete secret scanning or a security certification.

See the [security policy](../.github/SECURITY.md). Do not commit private assets or credentials.
