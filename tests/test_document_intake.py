import io
import tempfile
import unittest
import zipfile
from pathlib import Path
import pandas as pd
import openpyxl
import pyreadstat
from docx import Document
from src.document_intake import inspect_document,rows_to_csv
from src.archive_intake import inspect_archive

class DocumentIntakeTests(unittest.TestCase):
    def workbook(self):
        output=io.BytesIO();book=openpyxl.Workbook();sheet=book.active;sheet.title='Children'
        for row in [['child_id','age','sex'],['0001',10,1],['0002',11,2]]:sheet.append(row)
        book.create_sheet('Notes').append(['not a dataset'])
        book.save(output);return output.getvalue()

    def test_excel_sheet_selection_and_identifiers(self):
        content=self.workbook();listed=inspect_document(content,'data.xlsx')
        self.assertEqual(len(listed['tables']),2)
        self.assertFalse(listed['tables'][1]['available'])
        result=inspect_document(content,'data.xlsx','0')
        self.assertIn('0001,10,1',result['csv'])
        with self.assertRaises(ValueError):inspect_document(content,'data.xlsx','missing')
        with self.assertRaises(ValueError):inspect_document(content,'data.xlsx','1')

    def test_legacy_excel(self):
        content=(Path(__file__).parent/'fixtures/children.xls').read_bytes()
        self.assertEqual(inspect_document(content,'data.xls')['tables'][0]['rows'],2)
        self.assertIn('0001',inspect_document(content,'data.xls','0')['csv'])

    def test_spss_and_stata_preserve_codes(self):
        frame=pd.DataFrame({'child_id':['0001','0002'],'age':[10.,11.],'sex':[1.,2.]})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.sav';pyreadstat.write_sav(frame,str(p),variable_value_labels={'sex':{1:'male',2:'female'}})
            result=inspect_document(p.read_bytes(),'data.sav','0')
            self.assertIn('0001,10.0,1.0',result['csv'])
            p=Path(d)/'data.dta';frame.to_stata(p,write_index=False,value_labels={'sex':{1:'male',2:'female'}})
            result=inspect_document(p.read_bytes(),'data.dta','0')
            self.assertIn('0001,10.0,1.0',result['csv'])

    def test_word_tables_and_no_narrative_inference(self):
        document=Document();document.add_paragraph('This is not a child record.')
        output=io.BytesIO();document.save(output)
        with self.assertRaisesRegex(ValueError,'No structured'):inspect_document(output.getvalue(),'data.docx')
        table=document.add_table(rows=2,cols=2)
        table.cell(0,0).text='age';table.cell(0,1).text='sex';table.cell(1,0).text='10';table.cell(1,1).text='2'
        output=io.BytesIO();document.save(output)
        self.assertIn('10,2',inspect_document(output.getvalue(),'data.docx','0')['csv'])

    def test_pdf_tables(self):
        content=(Path(__file__).parent/'fixtures/children.pdf').read_bytes()
        listing=inspect_document(content,'data.pdf')
        self.assertEqual(listing['tables'][0]['rows'],2)
        result=inspect_document(content,'data.pdf',listing['tables'][0]['id'])
        self.assertIn('10',result['csv'])

    def test_workbook_in_zip(self):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:archive.writestr('folder/children.xlsx',self.workbook())
        listing=inspect_archive(stream.getvalue())
        self.assertEqual(listing['files'][0]['name'],'folder/children.xlsx')
        tables=inspect_archive(stream.getvalue(),'folder/children.xlsx')
        self.assertEqual(tables['tables'][0]['label'],'Children')
        selected=inspect_archive(stream.getvalue(),'folder/children.xlsx','0')
        self.assertIn('0001',selected['csv'])

    def test_wide_survey_supported_consistently(self):
        from src.data_intake import inspect_source
        rows=[[f'column_{i}' for i in range(439)],list(range(439))]
        self.assertEqual(len(inspect_source(rows_to_csv(rows))['columns']),439)
        with self.assertRaisesRegex(ValueError,'1,000 columns'):
            rows_to_csv([[str(i) for i in range(1001)],list(range(1001))])
        with self.assertRaisesRegex(ValueError,'1,000 columns'):
            inspect_source(','.join(str(i) for i in range(1001))+'\n'+','.join('1' for i in range(1001)))

    def test_bad_headers_width_limits_and_format(self):
        for rows in [[['age','age'],[10,11]],[['age',''],[10,1]],[['age'],[10,1]],[['age']]]:
            with self.assertRaises(ValueError):rows_to_csv(rows)
        with self.assertRaises(ValueError):rows_to_csv([['age']]+[[10]]*10001)
        with self.assertRaises(ValueError):inspect_document(b'invalid','data.xlsx')
        with self.assertRaises(ValueError):inspect_document(b'invalid','data.exe')
