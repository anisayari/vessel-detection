from contextlib import redirect_stderr, redirect_stdout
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

    def run_local_check(self, *extra):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["run_local.py", "--verify-only", *extra]),
            patch.object(run_local, "MODEL_PATH", self.path),
            patch.object(run_local, "ensure_model") as fetch,
            patch.object(run_local, "_ensure_venv") as setup,
            patch.object(run_local, "_run") as launch,
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            try:
                run_local.main()
                code = 0
            except SystemExit as exc:
                code = exc.code
        self.request.assert_not_called()
        fetch.assert_not_called()
        setup.assert_not_called()
        launch.assert_not_called()
        self.assertNotIn(str(self.path.parent), output.getvalue())
        return code, output.getvalue()

    def test_verify_only_never_bootstraps_a_missing_file(self):
        self.path = self.path.parent / "missing" / "best.pt"
        code, message = self.run_local_check()
        self.assertEqual(code, 1)
        self.assertIn("missing", message)
        self.assertFalse(self.path.parent.exists())

    def test_verify_only_reports_integrity_without_printing_private_paths(self):
        for data, status, message in [(self.data, 0, "matches"), (b"x", 1, "size"),
                                      (b"corrupt", 1, "SHA-256 mismatch")]:
            with self.subTest(status=status):
                self.path.write_bytes(data)
                code, diagnostic = self.run_local_check()
                self.assertEqual(code, status)
                self.assertIn(message, diagnostic)
                self.assertEqual(self.path.read_bytes(), data)
        with patch.object(Path, "lstat", side_effect=PermissionError(str(self.path))):
            self.assertEqual(self.run_local_check()[0], 1)

    def test_verify_only_rejects_download_flag(self):
        self.assertEqual(self.run_local_check("--download-only")[0], 2)

    def test_rejects_replaced_file_even_if_old_descriptor_was_valid(self):
        self.path.write_bytes(self.data)
        other = self.path.with_name("replacement.pt")
        other.write_bytes(b"corrupt")
        with patch.object(Path, "lstat", side_effect=[self.path.stat(), other.stat()]):
            with self.assertRaisesRegex(ValueError, "changed"):
                model_file.verify(self.path)

    def test_verify_only_rejects_directories(self):
        self.path.mkdir()
        code, message = self.run_local_check()
        self.assertEqual(code, 1)
        self.assertIn("regular file", message)

    def test_verify_only_rejects_links_to_valid_files(self):
        fixture = self.path.with_name("fixture.bin")
        fixture.write_bytes(self.data)
        try:
            self.path.symlink_to(fixture)
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links unavailable")
        code, message = self.run_local_check()
        self.assertEqual(code, 1)
        self.assertIn("regular file", message)
        self.assertEqual(fixture.read_bytes(), self.data)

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
