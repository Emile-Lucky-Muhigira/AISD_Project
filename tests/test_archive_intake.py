import io
import stat
import unittest
import zipfile
from src.archive_intake import inspect_archive


def make_zip(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in files:archive.writestr(name,data)
    return stream.getvalue()

class ArchiveIntakeTests(unittest.TestCase):
    def test_list_select_and_preserve_csv(self):
        text='student_age,gender\n10,female\n'
        data=make_zip([('children.csv',text),('household.csv','id,size\n1,4\n'),('readme.txt','notes')])
        listing=inspect_archive(data)
        self.assertEqual([f['name'] for f in listing['files']],['children.csv','household.csv'])
        self.assertEqual(inspect_archive(data,'children.csv')['csv'],text)
        with self.assertRaises(ValueError):inspect_archive(data,'missing.csv')

    def test_unsafe_paths_duplicates_and_links_rejected(self):
        for name in ('../escape.csv','/absolute.csv','C:/windows.csv','..\\escape.csv'):
            with self.assertRaisesRegex(ValueError,'unsafe'):inspect_archive(make_zip([(name,'x\n1')]))
        with self.assertRaisesRegex(ValueError,'duplicate'):inspect_archive(make_zip([('a.csv','a'),('a.csv','b')]))
        output=io.BytesIO()
        with zipfile.ZipFile(output,'w') as archive:
            entry=zipfile.ZipInfo('link.csv');entry.create_system=3;entry.external_attr=(stat.S_IFLNK|0o777)<<16
            archive.writestr(entry,'target')
        with self.assertRaisesRegex(ValueError,'links'):inspect_archive(output.getvalue())

    def test_invalid_and_oversized_archives(self):
        with self.assertRaises(ValueError):inspect_archive(b'not a zip')
        with self.assertRaises(ValueError):inspect_archive(make_zip([('file.xlsx','data')]))
        with self.assertRaises(ValueError):inspect_archive(b'0'*7_000_001)
        with self.assertRaisesRegex(ValueError,'200 entries'):inspect_archive(make_zip([(str(i)+'.txt','x') for i in range(201)]))
        data=make_zip([('huge.csv','x'*7_000_001)])
        self.assertFalse(inspect_archive(data)['files'][0]['available'])
        with self.assertRaises(ValueError):inspect_archive(data,'huge.csv')

    def test_encoding_and_binary_checks(self):
        text='student_age,gender\n10,female\n'
        data=make_zip([('utf16.csv',text.encode('utf-16'))])
        self.assertEqual(inspect_archive(data,'utf16.csv')['csv'],text)
        text='name,age\ncaf\u00e9,10\n'
        data=make_zip([('legacy.csv',text.encode('cp1252'))])
        self.assertEqual(inspect_archive(data,'legacy.csv')['csv'],text)
        with self.assertRaisesRegex(ValueError,'binary'):inspect_archive(make_zip([('binary.csv',b'abc\x00def')]),'binary.csv')
