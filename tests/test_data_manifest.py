import tempfile
import unittest
from pathlib import Path

from personality_llm import data_manifest


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


class DataManifestTests(unittest.TestCase):
    def entries(self, content=b"payload", url=None):
        return {"data/file.bin": {"sha256": data_manifest.hashlib.sha256(content).hexdigest(), "url": url}}

    def test_verify_reports_ok_missing_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = self.entries()
            self.assertEqual(data_manifest.verify(files, root), {"data/file.bin": "missing"})
            write(root / "data/file.bin", b"payload")
            self.assertEqual(data_manifest.verify(files, root), {"data/file.bin": "ok"})
            write(root / "data/file.bin", b"changed")
            self.assertEqual(data_manifest.verify(files, root), {"data/file.bin": "mismatch"})

    def test_fetch_downloads_only_when_checksum_matches(self):
        def good(url, destination):
            destination.write_bytes(b"payload")

        def bad(url, destination):
            destination.write_bytes(b"tampered")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = self.entries(url="https://example.invalid/file")
            self.assertEqual(data_manifest.fetch(files, root, opener=bad), {"data/file.bin": "checksum_mismatch"})
            self.assertFalse((root / "data/file.bin").exists())
            self.assertEqual(data_manifest.fetch(files, root, opener=good), {"data/file.bin": "downloaded"})
            self.assertEqual((root / "data/file.bin").read_bytes(), b"payload")
            self.assertEqual(data_manifest.fetch(files, root, opener=bad), {"data/file.bin": "ok"})

    def test_fetch_without_url_uses_override_or_reports_it(self):
        calls = []

        def opener(url, destination):
            calls.append(url)
            destination.write_bytes(b"payload")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = self.entries()
            self.assertEqual(data_manifest.fetch(files, root, opener=opener), {"data/file.bin": "no_url"})
            result = data_manifest.fetch(files, root, overrides={"data/file.bin": "https://x.invalid/a"},
                                         opener=opener)
            self.assertEqual(result, {"data/file.bin": "downloaded"})
            self.assertEqual(calls, ["https://x.invalid/a"])

    def test_parse_overrides_requires_path_and_url(self):
        self.assertEqual(data_manifest.parse_overrides(["a/b=http://x"]), {"a/b": "http://x"})
        with self.assertRaises(ValueError):
            data_manifest.parse_overrides(["broken"])

    def test_pinned_manifest_matches_local_copies_that_exist(self):
        files = data_manifest.load_manifest()
        self.assertTrue(files)
        for relative, status in data_manifest.verify(files).items():
            self.assertIn(status, {"ok", "missing"}, relative)
