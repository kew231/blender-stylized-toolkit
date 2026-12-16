import pathlib
import runpy
import unittest

M = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "tools/privacy_check.py"))

class PrivacyGateTests(unittest.TestCase):
    def test_private_files(self):
        for p in (".env", "nested/.env.dev", "private/notes.txt",
                  "model.blend2", "exports/result.py", "keys/id_ed25519",
                  "credentials-dev.json", "image.psd", "asset.GLB"):
            self.assertTrue(M["path_findings"](p), p)
        for p in (".env.example", "scripts/generate.py", "README.md"):
            self.assertFalse(M["path_findings"](p), p)

    def test_content_patterns(self):
        cases = [
            ("gh" + "p_" + "A" * 36, "credential-like token"),
            ("sk" + "-" + "a" * 48, "credential-like token"),
            ("-----BEGIN " + "PRIVATE KEY-----", "private key block"),
            ("C:" + "\\Users\\" + "Sample\\file.txt", "absolute user-home path"),
            ("/" + "home/" + "Sample/file.txt", "absolute user-home path"),
            ("sample" + "@" + "mail.test", "email address in source"),
        ]
        for value, category in cases:
            self.assertIn(category, M["content_findings"](value.encode()))
        self.assertFalse(M["content_findings"](b"normal source text"))
        self.assertFalse(M["content_findings"](b"sample@example.com"))
        self.assertIn("non-UTF-8 or binary file", M["content_findings"](b"\x00"))
        self.assertIn("oversize source file", M["content_findings"](b"x"*(M["MAX_BYTES"]+1)))

if __name__ == "__main__":
    unittest.main()
