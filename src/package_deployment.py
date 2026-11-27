"""Build the allowlisted Azure ZIP. Run: python -m src.package_deployment."""
from pathlib import Path
import hashlib
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def build():
    target=ROOT/'deployment'/'ElimuSentry.zip'
    target.parent.mkdir(parents=True,exist_ok=True)
    files=[p for folder in ('src','ui') for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo')]
    files += [ROOT/p for p in ('requirements-dashboard.txt','data/processed/selected_model.joblib','phase2_implementation/selected_model_metrics.csv','phase2_implementation/temporal_precision_recall_f1.csv')]
    files += [ROOT/'data/processed/uwezo_demo'/name for name in ('Uwezo_TZ2017_demo.csv','profile.json')]
    for p in files+[ROOT/'requirements-cloud.txt']:
        if not p.is_file():raise FileNotFoundError(p)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):archive.write(p,p.relative_to(ROOT).as_posix())
        archive.write(ROOT/'requirements-cloud.txt','requirements.txt')
    with zipfile.ZipFile(target) as archive:
        if archive.testzip():raise RuntimeError('Archive integrity check failed.')
    print(target)
    print('SHA256:',hashlib.sha256(target.read_bytes()).hexdigest())
    return target

if __name__=='__main__':build()
