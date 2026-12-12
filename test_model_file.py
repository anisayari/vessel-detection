import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_file
import run_local


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "best.pt"
        self.data = b"fixture"
        for name, value in (
            ("EXPECTED_BYTES", len(self.data)),
            ("EXPECTED_SHA256", hashlib.sha256(self.data).hexdigest()),
        ):
            context = patch.object(model_file, name, value)
            context.start()
            self.addCleanup(context.stop)
        context = patch.object(model_file.urllib.request, "urlopen")
        self.request = context.start()
        self.addCleanup(context.stop)

    def test_valid_file_checked_without_network(self):
        self.path.write_bytes(self.data)
        model_file.ensure_model(self.path)
        self.request.assert_not_called()

    def test_corrupt_existing_file_is_preserved(self):
        self.path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_file.ensure_model(self.path)
        self.assertEqual(self.path.read_bytes(), b"corrupt")
        self.request.assert_not_called()

    def test_bad_transfer_never_published(self):
        for body in (b"", b"bad", b"corrupt", self.data + b"extra"):
            self.request.return_value = io.BytesIO(body)
            with self.assertRaises(ValueError):
                model_file.ensure_model(self.path)
            self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_interrupted_transfer_leaves_no_partial_file(self):
        class Broken(io.BytesIO):
            def read(self, size):
                if self.tell():
                    raise TimeoutError
                return super().read(size)

        self.request.return_value = Broken(b"abc")
        with self.assertRaises(TimeoutError):
            model_file.ensure_model(self.path)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_valid_transfer_and_reuse(self):
        self.request.return_value = io.BytesIO(self.data)
        model_file.ensure_model(self.path)
        model_file.ensure_model(self.path)
        self.assertEqual(self.path.read_bytes(), self.data)
        self.request.assert_called_once_with(model_file.MODEL_URL, timeout=60)

    @patch.object(sys, "argv", ["run_local.py", "--download-only"])
    @patch.object(run_local, "ensure_model")
    @patch.object(run_local, "_ensure_venv")
    @patch.object(run_local, "_run")
    def test_download_only_is_independent_of_dependencies(self, run, venv, ensure):
        run_local.main()
        ensure.assert_called_once()
        run.assert_not_called()
        venv.assert_not_called()
