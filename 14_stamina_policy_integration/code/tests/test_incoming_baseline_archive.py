from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import incoming_baseline_archive as archive


class BaselineArchiveTest(unittest.TestCase):
    def test_roundtrip_retry_and_corrupt_part(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, assets, output = (root / n for n in ('source', 'cache', 'restored'))
            source.mkdir()
            array = source / 'reference.npy'
            np.save(array, np.full((3, 3, 8192, 1), .5))
            metadata = source / 'reference.json'
            metadata.write_bytes(b'{"budget_a":10.0,"budget_b":20.0}\r\n')
            specs = {p.suffix: dict(relative=p.name, bytes=p.stat().st_size, sha256=archive.digest(p))
                     for p in (array, metadata)}
            with patch.object(archive, 'expected', return_value={'p25_p25': specs}):
                with patch.object(archive, 'PART_BYTES', 90_000):
                    archive.pack(root, source, assets)
                    archive.restore(root, output, assets)
                    archive.restore(root, output, assets)
                    self.assertEqual(array.read_bytes(), (output / array.name).read_bytes())
                    self.assertEqual(metadata.read_bytes(), (output / metadata.name).read_bytes())
                    first = sorted(assets.glob('*.zst'))[0]
                    first.write_bytes(first.read_bytes()[:-1])
                    with self.assertRaisesRegex(ValueError, 'Damaged'):
                        archive.restore(root, root / 'invalid', assets)
                    self.assertFalse((root / 'invalid' / array.name).exists())
                (output / array.name).write_bytes(b'existing result')
                with self.assertRaises(FileExistsError):
                    archive.restore(root, output, assets)
                self.assertEqual((output / array.name).read_bytes(), b'existing result')

    def test_rejects_path_outside_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'outside runtime'):
                archive.output_path(Path(temp), '../other.npy')
