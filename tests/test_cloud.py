import base64
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from src.cloud import create_app
from src.dashboard import Dashboard, ROOT

class CloudTests(unittest.TestCase):
    def test_missing_secret_fails_closed(self):
        with patch.dict(os.environ, {'ELIMU_PASSWORD':''}):
            with self.assertRaises(RuntimeError): create_app()

    def test_authentication_scoring_export_and_persistence(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'ELIMU_USERNAME':'evaluator','ELIMU_PASSWORD':'test-only-secret-not-for-deployment'}):
            db=Path(directory)/'review.sqlite3'
            dashboard=Dashboard(database=db)
            client=create_app(dashboard).test_client()
            self.assertEqual(client.get('/healthz').status_code,200)
            for route in ('/','/api/config','/api/cohorts','/api/evidence','/export.csv','/demo.csv'):
                self.assertEqual(client.get(route).status_code,401)
            auth={'Authorization':'Basic '+base64.b64encode(b'evaluator:test-only-secret-not-for-deployment').decode()}
            config=client.get('/api/config',headers=auth).get_json()
            self.assertEqual(client.post('/api/demo',headers=auth,json={}).status_code,403)
            headers={**auth,'X-Review-Token':config['token']}
            cohort=client.post('/api/demo',headers=headers,json={}).get_json()
            self.assertEqual(len(cohort['children']),60)
            self.assertEqual(sum(c['selected'] for c in cohort['children']),12)
            child=cohort['children'][0]['id']
            self.assertEqual(client.post('/api/review',headers=headers,json=dict(cohort=cohort['id'],child=child,status='Reviewed',note='Synthetic test')).status_code,200)
            response=client.get('/export.csv',headers=auth,query_string=dict(cohort=cohort['id'],priority='priority'))
            self.assertEqual(response.status_code,200)
            record=client.get('/processing.json',headers=auth,query_string={'cohort':cohort['id']})
            self.assertEqual(record.status_code,200)
            self.assertEqual(record.get_json()['quality']['rows'],60)
            self.assertNotIn('children',record.get_json())
            self.assertIn('attachment',response.headers['Content-Disposition'])
            self.assertEqual(len(response.text.splitlines()),13)
            restarted=Dashboard(database=db)
            self.assertEqual(restarted.cohort(cohort['id'])['children'][0]['review']['note'],'Synthetic test')
            self.assertEqual(client.post('/api/score',headers=headers,json={'csv':'age\n99','basis':'2009_10'}).status_code,400)

            params=dict(csv=client.get('/demo.csv',headers=auth).text,mapping={k:k for k in ['FPrimary','hhmid']+list(config['fields'])},basis='2009_10',travel='round_trip_minutes')
            inspected=client.post('/api/inspect',headers=headers,json={'csv':params['csv']})
            self.assertEqual(inspected.status_code,200)
            preview=client.post('/api/preview',headers=headers,json=params)
            self.assertEqual(preview.status_code,200)
            self.assertEqual(client.post('/api/score',headers=headers,json=params).status_code,400)
            confirmed={**params,'confirmed':True,'digest':preview.get_json()['digest']}
            self.assertEqual(client.post('/api/score',headers=headers,json=confirmed).status_code,200)
            from src.dashboard import synthetic_demo
            idless={**params,'csv':synthetic_demo().drop(columns=['FPrimary','hhmid']).to_csv(index=False),
                    'mapping':{**params['mapping'],'FPrimary':'','hhmid':''}}
            idless_preview=client.post('/api/preview',headers=headers,json=idless)
            self.assertEqual(idless_preview.status_code,200)
            self.assertEqual(idless_preview.json['audit']['generated_identifiers'],['FPrimary','hhmid'])
            saved=client.post('/api/score',headers=headers,json={**idless,'confirmed':True,'digest':idless_preview.json['digest']})
            self.assertEqual(saved.status_code,200)
            self.assertEqual(len(saved.json['children']),60)
            self.assertEqual(saved.json['provenance']['generated_identifiers'],['FPrimary','hhmid'])
            confirmed['basis']='2013_14'
            self.assertEqual(client.post('/api/score',headers=headers,json=confirmed).status_code,400)

            with patch.dict(os.environ,{'ELIMU_ENABLE_EXTERNAL_DEMO':'0'}):
                self.assertFalse(client.get('/api/config',headers=auth).json['external_demo_available'])
                self.assertEqual(client.get('/api/uwezo-demo',headers=auth).status_code,404)
                self.assertEqual(client.get('/uwezo-demo.csv',headers=auth).status_code,404)
            with patch('src.uwezo_demo.demo_available',return_value=True), patch('src.uwezo_demo.load_demo',return_value={'report':{'scoring_allowed':False}}):
                demo=client.get('/api/uwezo-demo',headers=auth)
                self.assertEqual(demo.status_code,200)
                self.assertFalse(demo.get_json()['report']['scoring_allowed'])
            self.assertEqual(client.get('/api/uwezo-demo').status_code,401)

            import io,zipfile
            output=io.BytesIO()
            with zipfile.ZipFile(output,'w') as zipped:zipped.writestr('children.csv','student_age,gender\n10,female\n')
            zipped=output.getvalue()
            self.assertEqual(client.post('/api/archive',data=zipped,content_type='application/zip').status_code,401)
            listing=client.post('/api/archive',headers=headers,data=zipped,content_type='application/zip')
            self.assertEqual(listing.status_code,200)
            self.assertEqual(listing.get_json()['files'][0]['name'],'children.csv')
            selected=client.post('/api/archive?member=children.csv',headers=headers,data=zipped,content_type='application/zip')
            self.assertEqual(selected.status_code,200)
            self.assertIn('student_age,gender',selected.get_json()['csv'])

            from tests.test_document_intake import DocumentIntakeTests
            workbook=DocumentIntakeTests().workbook()
            self.assertEqual(client.post('/api/document?filename=children.xlsx',data=workbook).status_code,401)
            listed=client.post('/api/document?filename=children.xlsx',data=workbook,headers=headers)
            self.assertEqual(listed.status_code,200)
            self.assertEqual(listed.get_json()['tables'][0]['label'],'Children')
            converted=client.post('/api/document?filename=children.xlsx&table=0',data=workbook,headers=headers)
            self.assertEqual(converted.status_code,200)
            self.assertEqual(converted.get_json()['sample'][1][0],'0001')
