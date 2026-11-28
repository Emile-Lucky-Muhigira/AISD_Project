"""Upload size boundaries and transport overhead."""
import io
import unittest
import zipfile
from src.intake_limits import MAX_FILE_BYTES, MAX_REQUEST_BYTES
from src.data_intake import read_source
from src.archive_intake import inspect_archive

class UploadLimitsTest(unittest.TestCase):
    def test_large_csv_and_zip_member(self):
        # Wide, valid table above the former 7 MB limit, within 10,000 rows.
        text = 'age,padding\n' + ('10,' + 'x' * 1000 + '\n') * 8000
        self.assertGreater(len(text.encode()), 7_000_000)
        self.assertEqual(len(read_source(text)), 8000)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as archive:
            archive.writestr('children.csv', text)
        self.assertTrue(inspect_archive(buf.getvalue())['files'][0]['available'])
        self.assertEqual(inspect_archive(buf.getvalue(), 'children.csv')['csv'], text)

    def test_oversized_file_rejected(self):
        with self.assertRaisesRegex(ValueError, '25 MB'):
            read_source('x' * (MAX_FILE_BYTES + 1))
        with self.assertRaisesRegex(ValueError, '25 MB'):
            inspect_archive(b'x' * (MAX_FILE_BYTES + 1))

    def test_json_escape_allowance(self):
        self.assertGreater(MAX_REQUEST_BYTES, MAX_FILE_BYTES * 6)
