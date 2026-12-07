import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.data_dir = Path(temp_dir.name) / "test data" / "tile"

    def run_audit(self):
        return subprocess.run(
            [sys.executable, "-m", "tile_defect_detection.audit",
             "--data-dir", str(self.data_dir)],
            capture_output=True,
            text=True,
        )

    def test_counts_only_images_in_the_original_splits(self):
        for relative_path in (
            "train/good/000.png",
            "train/good/001.PNG",
            "train/good/notes.txt",
            "train/good/folder.png/nested.png",
            "test/good/000.png",
            "test/oil/000.png",
            "test/crack/000.png",
            "test/crack/001.png",
            "test/info.txt",
            "ground_truth/crack/000_mask.png",
        ):
            path = self.data_dir / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        result = self.run_audit()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.splitlines(), [
            "train/good: 2",
            "test/good: 1",
            "test/crack: 2",
            "test/oil: 1",
            "Total defective test images: 3",
        ])

    def test_reports_missing_path(self):
        self.assert_directory_error(self.data_dir)

    def test_reports_missing_required_directories(self):
        self.data_dir.mkdir(parents=True)
        self.assert_directory_error(self.data_dir / "train" / "good")

        (self.data_dir / "train" / "good").mkdir(parents=True)
        self.assert_directory_error(self.data_dir / "test" / "good")

    def test_reports_file_instead_of_directory(self):
        self.data_dir.parent.mkdir(parents=True)
        self.data_dir.touch()
        self.assert_directory_error(self.data_dir)

    def assert_directory_error(self, missing_directory):
        result = self.run_audit()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("error: missing or not a directory:", result.stderr)
        self.assertIn(str(missing_directory), result.stderr)
