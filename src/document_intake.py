"""Explicit table imports. No OCR, formula evaluation, macros or automatic joins."""
from .intake_limits import MAX_FILE_BYTES
import csv
import io
from pathlib import Path
import tempfile
import zipfile
import pandas as pd

SUPPORTED={'.csv','.xlsx','.xls','.sav','.dta','.pdf','.docx'}
MAX_ROWS=10000
MAX_COLUMNS=1000

def check_office_zip(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entries=archive.infolist()
        if len(entries)>2000 or sum(e.file_size for e in entries)>100_000_000:
            raise ValueError('Office document exceeds the expanded-size or entry limit.')
        if any(e.flag_bits&1 for e in entries):raise ValueError('Encrypted Office files are not supported.')

def rows_to_csv(rows):
    if len(rows)<2:raise ValueError('The selected table needs a header and at least one data row.')
    if len(rows)-1>MAX_ROWS:raise ValueError('The selected table exceeds 10,000 data rows.')
    header=[str(v).strip() if v is not None else '' for v in rows[0]]
    if not header or len(header)>MAX_COLUMNS or any(not h for h in header):raise ValueError('The first table row must contain nonblank headers (up to 1,000 columns).')
    if len(set(header))!=len(header):raise ValueError('The selected table has duplicate headers. Correct them in the source file.')
    if any(len(row)!=len(header) for row in rows):raise ValueError('Table rows have inconsistent widths; review merged cells or export a clean CSV.')
    stream=io.StringIO(newline='');writer=csv.writer(stream);writer.writerow(header)
    writer.writerows(rows[1:]);text=stream.getvalue()
    if len(text.encode('utf-8'))>MAX_FILE_BYTES:raise ValueError('Converted CSV exceeds 25 MB. Prepare a smaller table.')
    return text

def inspect_document(content,filename,table=None):
    if not isinstance(content,bytes) or not 0<len(content)<=MAX_FILE_BYTES:raise ValueError('Choose a file smaller than 25 MB.')
    extension=Path(filename).suffix.lower()
    if extension not in SUPPORTED-{'.csv'}:raise ValueError('Supported table documents: XLSX, XLS, SAV, DTA, PDF and DOCX.')
    notes=[];tables=[];rows_by_id={}
    try:
        if extension in ('.xlsx','.docx'):check_office_zip(content)
        if extension=='.xlsx':
            import openpyxl
            book=openpyxl.load_workbook(io.BytesIO(content),read_only=True,data_only=False,keep_links=False)
            try:
                if len(book.worksheets)>50:raise ValueError('Workbook has more than 50 worksheets.')
                for i,sheet in enumerate(book.worksheets):
                    key=str(i);allowed=1<sheet.max_row<=10001 and sheet.max_column<=MAX_COLUMNS
                    tables.append(dict(id=key,label=sheet.title,rows=max(sheet.max_row-1,0),columns=sheet.max_column,available=allowed))
                    if table==key and allowed:rows_by_id[key]=list(sheet.iter_rows(values_only=True))
            finally:book.close()
            notes.append('First row is treated as headers. Formulas are imported as formula text, never evaluated. Check leading-zero identifiers and number formats.')
        elif extension=='.xls':
            import xlrd
            book=xlrd.open_workbook(file_contents=content,on_demand=True)
            try:
                if book.nsheets>50:raise ValueError('Workbook has more than 50 worksheets.')
                for i in range(book.nsheets):
                    sheet=book.sheet_by_index(i);key=str(i);allowed=1<sheet.nrows<=10001 and sheet.ncols<=MAX_COLUMNS
                    tables.append(dict(id=key,label=sheet.name,rows=max(sheet.nrows-1,0),columns=sheet.ncols,available=allowed))
                    if table==key and allowed:rows_by_id[key]=[sheet.row_values(r) for r in range(sheet.nrows)]
            finally:book.release_resources()
            notes.append('Legacy XLS uses stored cell values. Formulas are not recalculated. Check identifiers, dates and category codes.')
        elif extension in ('.sav','.dta'):
            if extension=='.sav':
                import pyreadstat
                with tempfile.TemporaryDirectory(prefix='elimu-import-') as directory:
                    path=Path(directory)/'dataset.sav';path.write_bytes(content)
                    frame,meta=pyreadstat.read_sav(str(path),row_limit=10001,apply_value_formats=False)
                notes.append('SPSS numeric value codes are preserved; missing values remain blank. Confirm labels and units from your codebook.')
            else:
                with pd.read_stata(io.BytesIO(content),iterator=True,convert_categoricals=False,convert_dates=False) as reader:
                    frame=reader.get_chunk(10001)
                notes.append('Stata value codes are preserved; dates remain source numeric values. Confirm labels and units from your codebook.')
            if len(frame)>MAX_ROWS or len(frame.columns)>MAX_COLUMNS:raise ValueError('Dataset exceeds 10,000 rows or 1,000 columns. Prepare a subset first.')
            frame=frame.astype(object).where(frame.notna(),None)
            tables=[dict(id='0',label='Data table',rows=len(frame),columns=len(frame.columns),available=bool(len(frame)))]
            if table=='0':rows_by_id['0']=[list(frame.columns)]+frame.values.tolist()
        elif extension=='.docx':
            from docx import Document
            document=Document(io.BytesIO(content))
            if len(document.tables)>50:raise ValueError('Word document has more than 50 tables.')
            for i,item in enumerate(document.tables):
                key=str(i);count=len(item.rows);columns=len(item.columns);allowed=1<count<=10001 and columns<=MAX_COLUMNS
                tables.append(dict(id=key,label=f'Word table {i+1}',rows=max(count-1,0),columns=columns,available=allowed))
                if table==key and allowed:rows_by_id[key]=[[cell.text for cell in row.cells] for row in item.rows]
            notes.append('Structured Word tables only. First row must contain headers. Narrative text and images are not interpreted as records.')
        elif extension=='.pdf':
            import pdfplumber
            with pdfplumber.open(io.BytesIO(content)) as document:
                if len(document.pages)>20:raise ValueError('PDF exceeds 20 pages. Upload the relevant pages as a smaller PDF.')
                for page_number,page in enumerate(document.pages,1):
                    for i,rows in enumerate(page.extract_tables(),1):
                        if len(tables)>=50:raise ValueError('PDF contains more than 50 detected tables.')
                        key=f'{page_number}:{i}';columns=len(rows[0]) if rows else 0;allowed=1<len(rows)<=10001 and columns<=MAX_COLUMNS
                        tables.append(dict(id=key,label=f'Page {page_number}, table {i}',rows=max(len(rows)-1,0),columns=columns,available=allowed))
                        if table==key and allowed:rows_by_id[key]=rows
                    page.close()
            notes.append('Detected text tables only; no OCR. Review extraction carefully. Tables across pages are not merged automatically.')
        if not tables:raise ValueError('No structured tables found. Scanned pages and narrative documents need a reviewed CSV or Excel table first.')
        if table is None:return dict(tables=tables,notes=notes,name=filename)
        match=next((item for item in tables if item['id']==table),None)
        if not match:raise ValueError('Choose a table present in this file.')
        if not match['available']:raise ValueError('This table is empty or exceeds row/column limits.')
        text=rows_to_csv(rows_by_id[table])
        return dict(csv=text,name=filename+' → '+match['label'],notes=notes,format=extension,sample=list(csv.reader(io.StringIO(text)))[:6])
    except ValueError:raise
    except Exception as error:
        raise ValueError('Unable to read this file. Check that it is not damaged, encrypted or a different format renamed with this extension.') from error
