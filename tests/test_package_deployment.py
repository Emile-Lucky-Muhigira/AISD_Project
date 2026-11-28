import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from src.package_deployment import build

class PackageDeploymentTests(unittest.TestCase):
    def test_standard_package_excludes_external_records_and_private_state(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            files={'src/app.py':'# source','ui/index.html':'test','requirements-dashboard.txt':'# deps','requirements-cloud.txt':'# cloud','data/processed/selected_model.joblib':'trusted fixture','phase2_implementation/selected_model_metrics.csv':'n\n1','phase2_implementation/temporal_precision_recall_f1.csv':'f1\n0.2','data/processed/uwezo_demo/Uwezo_TZ2017_demo.csv':'private records','data/processed/uwezo_demo/profile.json':'{}','data/processed/dashboard.sqlite3':'private database','data/raw/survey.csv':'private survey'}
            for name,value in files.items():
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf-8')
            with patch('src.package_deployment.ROOT',root),contextlib.redirect_stdout(io.StringIO()):
                archive=build()
                with zipfile.ZipFile(archive) as z:
                    names=z.namelist()
                    self.assertIn('data/processed/selected_model.joblib',names)
                    self.assertFalse(any('uwezo_demo' in n or 'sqlite3' in n or 'data/raw' in n for n in names))
                archive=build(include_external_demo=True)
                with zipfile.ZipFile(archive) as z:self.assertIn('data/processed/uwezo_demo/profile.json',z.namelist())
                for name in ('Uwezo_TZ2017_demo.csv','profile.json'):(root/'data/processed/uwezo_demo'/name).unlink()
                build()
