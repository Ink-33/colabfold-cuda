"""CPU-only Chai-1 export checks with synthetic tensors and in-memory codec doubles."""
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

PAIR = 'diffuser/chai1_structure_token_pair'
BOND = 'diffuser/chai1_structure_bond'
SHARD = 'weights-chai1-structure.f32.bin'


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


# A reversible record stream lets the tests damage just one field of an encoded record.
def encode(scope, name, array):
    stream = io.BytesIO()
    stream.write(f'{scope}\t{name}\n'.encode())
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def read(stream):
    while line := stream.readline():
        scope, name = line.decode().rstrip('\n').split('\t')
        yield scope, name, np.load(stream, allow_pickle=False)


class ChaiStructureExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'manifest.json'
        self.shard = self.root / SHARD
        self.path = self.root / 'chai1.bin.zst'
        self.manifest.write_text('{"tensors": {}, "float32Tensors": ["old/bias"]}')
        self.shard.write_bytes(b'previous shard')
        self.w = np.arange(512 * 163, dtype='<f4').reshape(512, 163) / 128
        self.b = np.arange(512, dtype='<f4')
        self.bond = -self.b[:, None]

    def export(self):
        def tensor(x):
            return SimpleNamespace(numpy=lambda: x)

        features = {'input_projs.TOKEN_PAIR.0.weight': tensor(self.w),
                    'input_projs.TOKEN_PAIR.0.bias': tensor(self.b)}
        load = mock.Mock(side_effect=[SimpleNamespace(state_dict=lambda: features),
                                      SimpleNamespace(state_dict=lambda: {'weight': tensor(self.bond)})])
        torch = SimpleNamespace(jit=SimpleNamespace(load=load))
        args = ['export_chai1_structure_pair.py', '--assets', str(self.root), '--bundle', str(self.root)]
        with mock.patch.dict(sys.modules, {'torch': torch}), mock.patch.object(sys, 'argv', args), \
                redirect_stdout(io.StringIO()):
            load_tool('export_chai1_structure_pair').main()

    def assert_export_refused(self, message):
        before = self.manifest.read_bytes(), self.shard.read_bytes()
        with self.assertRaisesRegex(SystemExit, message):
            self.export()
        self.assertEqual(before, (self.manifest.read_bytes(), self.shard.read_bytes()))

    def test_short_bias_would_export_an_empty_tensor(self):
        self.b = self.b[:256]
        self.assert_export_refused('unexpected shapes')

    def test_nonfinite_structure_weight_does_not_replace_shard(self):
        self.bond[-1, 0] = np.nan
        self.assert_export_refused('non-finite')

    def test_shard_layout_and_structure_half_only(self):
        self.w[0, 0] = np.nan  # unused trunk half
        self.export()
        manifest = json.loads(self.manifest.read_text())
        self.assertCountEqual(manifest['float32Tensors'], ['old/bias', PAIR + '/bias'])
        offset = 0
        for key, expected in [(PAIR + '/weights', self.w[256:].T),
                              (PAIR + '/bias', self.b[256:]), (BOND + '/weights', self.bond[256:].T)]:
            self.assertEqual(manifest['tensors'][key], dict(file=SHARD, shape=list(expected.shape),
                                                          byteOffset=offset, dtype='float32'))
            data = np.fromfile(self.shard, '<f4', count=expected.size, offset=offset)
            np.testing.assert_array_equal(data.reshape(expected.shape), expected)
            offset += expected.nbytes
        self.assertEqual(self.shard.stat().st_size, offset)

    def prepare_blob(self, dtype=np.float32):
        self.export()
        self.kept = (encode('trunk', 'bias', np.array([0., 1.], dtype)) +
                     encode('trunk', 'weights', np.array([[1, -2]], np.int8)) +
                     encode('trunk', 'weights__q_scale', np.array([0.5, 0.25], '<f4')))
        self.path.write_bytes(self.kept + encode(PAIR, 'bias', np.zeros(256, dtype)))

    def rewrite(self, encoder=encode):
        params = SimpleNamespace(encode_record=encoder, read_records=read)
        model = SimpleNamespace(params=params)
        zstd = SimpleNamespace(ZstdDecompressor=lambda: SimpleNamespace(stream_reader=lambda f: f),
                               ZstdCompressor=lambda **kw: SimpleNamespace(compress=lambda data: data))
        modules = {'zstandard': zstd, 'alphafold3': SimpleNamespace(model=model), 'alphafold3.model': model}
        args = ['add_chai1_structure_to_blob.py', '--bundle', str(self.root),
                '--reference', str(self.root), str(self.path)]
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, 'argv', args), \
                mock.patch.object(sys, 'path', sys.path.copy()), redirect_stdout(io.StringIO()):
            load_tool('add_chai1_structure_to_blob').main()

    def assert_rewrite_refused(self, error, message, encoder=encode):
        before = self.path.read_bytes()
        with self.assertRaisesRegex(error, message):
            self.rewrite(encoder)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.path.with_name(self.path.name + '.part').exists())

    def assert_shape_refused(self, name, shape):
        self.prepare_blob()
        manifest = json.loads(self.manifest.read_text())
        manifest['tensors'][name]['shape'] = shape
        self.manifest.write_text(json.dumps(manifest))
        self.assert_rewrite_refused(RuntimeError, name + ' has shape')

    def test_swapped_bundle_axes_have_the_same_byte_count(self):
        self.assert_shape_refused(PAIR + '/weights', [256, 163])

    def test_boolean_bond_dimension_is_not_an_integer(self):
        self.assert_shape_refused(BOND + '/weights', [True, 256])

    def test_float_bias_dimension_is_not_an_integer(self):
        self.assert_shape_refused(PAIR + '/bias', [256.0])

    def test_nonfinite_value_in_existing_float32_shard(self):
        self.prepare_blob()
        with self.shard.open('r+b') as f:
            f.write(np.array([-np.inf], '<f4').tobytes())
        self.assert_rewrite_refused(SystemExit, 'non-finite')

    def test_finite_float32_overflows_in_half_precision_blob(self):
        self.b[511] = 70000
        self.prepare_blob(np.float16)
        self.assert_rewrite_refused(SystemExit, 'non-finite')

    def test_truncated_round_trip_still_reports_count_mismatch(self):
        self.prepare_blob()

        def truncate(scope, name, array):
            return b'' if scope == BOND else encode(scope, name, array)

        self.assert_rewrite_refused(RuntimeError, 'round-trip record count mismatch', truncate)

    def test_changed_kept_bytes_even_if_numerically_equal(self):
        self.prepare_blob()

        def flip_sign(scope, name, array):
            if (scope, name) == ('trunk', 'bias'):
                array = array.copy()
                array[0] = -0.0
            return encode(scope, name, array)

        self.assert_rewrite_refused(RuntimeError, 'round-trip', flip_sign)

    def test_wrong_replacement_key_with_same_record_count(self):
        self.prepare_blob()

        def rename(scope, name, array):
            return encode(PAIR if scope == BOND else scope, name, array)

        self.assert_rewrite_refused(RuntimeError, 'round-trip', rename)

    def test_wrong_replacement_dtype_with_same_bytes(self):
        self.prepare_blob()

        def retype(scope, name, array):
            return encode(scope, name, array.view('i4') if scope == BOND else array)

        self.assert_rewrite_refused(RuntimeError, 'round-trip', retype)

    def test_wrong_replacement_shape_with_same_bytes(self):
        self.prepare_blob()

        def reshape(scope, name, array):
            return encode(scope, name, array.T if scope == BOND else array)

        self.assert_rewrite_refused(RuntimeError, 'round-trip', reshape)

    def test_replacement_is_idempotent_and_uses_the_blob_precision(self):
        for dtype, large in [(np.float16, 65504), (np.float32, 70000)]:
            with self.subTest(dtype=dtype):
                self.b[511] = large
                self.prepare_blob(dtype)
                expected = (self.kept + encode(PAIR, 'weights', self.w[256:].T.astype(dtype, order='C')) +
                            encode(PAIR, 'bias', self.b[256:].astype(dtype)) +
                            encode(BOND, 'weights', self.bond[256:].T.astype(dtype)))
                self.rewrite()
                self.assertEqual(self.path.read_bytes(), expected)
                self.rewrite()
                self.assertEqual(self.path.read_bytes(), expected)


if __name__ == '__main__':
    unittest.main()
