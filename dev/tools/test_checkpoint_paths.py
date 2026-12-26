"""A checkpoint directory is a literal path, even when its name contains brackets."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

if __package__:
    from . import export_mfold as export
else:
    import export_mfold as export


class CheckpointPaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run[1]"
        self.root.mkdir()
        other = self.root.with_name("run1")
        other.mkdir()
        (other / "data.safetensors").write_bytes(b"other")

    def test_neighbor_does_not_hide_a_cached_step(self):
        step = self.root / "saved" / "step-10"
        step.mkdir(parents=True)
        (step / "data.safetensors").write_bytes(b"selected")
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            self.assertEqual(Path(export.find_checkpoint(self.root, "saved")), step)

    def test_reader_opens_only_the_selected_shards(self):
        (self.root / "data.safetensors").write_bytes(b"selected")
        reader = types.SimpleNamespace(load_file=lambda path: {"weight": Path(path).read_bytes()})
        with mock.patch.dict(sys.modules, {"safetensors.numpy": reader}):
            self.assertEqual(export.read_tensors(self.root), {"weight": b"selected"})


if __name__ == "__main__":
    unittest.main()
