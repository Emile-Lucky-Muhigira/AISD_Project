"""Bounded ZIP reading for table-file selection; no files are extracted to disk."""
from .intake_limits import MAX_FILE_BYTES
import io
import stat
import zipfile
from pathlib import PurePosixPath

MAX_UPLOAD=MAX_FILE_BYTES
MAX_EXPANDED=100_000_000
MAX_MEMBERS=200

def inspect_archive(content, member=None, table=None):
    if not isinstance(content,bytes) or not 0<len(content)<=MAX_UPLOAD:
        raise ValueError('Choose a ZIP smaller than 25 MB.')
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries=archive.infolist()
            if len(entries)>MAX_MEMBERS:raise ValueError('ZIP contains more than 200 entries. Create a smaller archive.')
            if sum(e.file_size for e in entries)>MAX_EXPANDED:raise ValueError('ZIP expands beyond the 100 MB archive limit.')
            names=set();candidates=[]
            for entry in entries:
                name=entry.filename
                path=PurePosixPath(name.replace('\\','/'))
                if path.is_absolute() or '..' in path.parts or ':' in name or '\x00' in name:
                    raise ValueError('ZIP contains an unsafe file path.')
                if name in names:raise ValueError('ZIP contains duplicate file names.')
                names.add(name)
                if stat.S_ISLNK(entry.external_attr>>16):raise ValueError('ZIP symbolic links are not supported.')
                if entry.flag_bits&1:raise ValueError('Password-protected ZIP files are not supported.')
                if entry.is_dir() or PurePosixPath(name).suffix.lower() not in {'.csv','.xlsx','.xls','.sav','.dta','.pdf','.docx'} or '__MACOSX' in path.parts:continue
                allowed=0<entry.file_size<=MAX_UPLOAD and entry.file_size<=max(entry.compress_size,1)*200
                candidates.append(dict(name=name,bytes=entry.file_size,available=allowed,
                    reason='' if allowed else 'Empty, larger than 25 MB uncompressed, or excessive compression. Prepare a smaller file.'))
            if not candidates:raise ValueError('No supported table files found. Supported: CSV, XLSX, XLS, SAV, DTA, PDF and DOCX.')
            if member is None:return dict(files=candidates,note='Choose one data file. Child, household and school tables are not merged automatically.')
            selected=next((e for e in candidates if e['name']==member),None)
            if not selected:raise ValueError('The selected file is not present in this ZIP.')
            if not selected['available']:raise ValueError(selected['reason'])
            with archive.open(member) as stream:
                raw=stream.read(MAX_UPLOAD+1)
            if len(raw)>MAX_UPLOAD:raise ValueError('The selected file is larger than 25 MB.')
            if PurePosixPath(member).suffix.lower()!='.csv':
                from .document_intake import inspect_document
                return inspect_document(raw,member,table)
            if raw.startswith((b'\xff\xfe',b'\xfe\xff')):
                encoding='utf-16'
            else:
                try:raw.decode('utf-8-sig');encoding='utf-8-sig'
                except UnicodeDecodeError:encoding='cp1252'
            try:text=raw.decode(encoding)
            except UnicodeDecodeError as error:raise ValueError('Save the selected CSV as UTF-8 and try again.') from error
            if '\x00' in text:raise ValueError('The selected file contains binary content, not supported CSV text.')
            return dict(name=member,csv=text,encoding=encoding)
    except (zipfile.BadZipFile,zipfile.LargeZipFile,NotImplementedError,RuntimeError,EOFError) as error:
        raise ValueError('The ZIP is damaged or uses an unsupported compression method.') from error
