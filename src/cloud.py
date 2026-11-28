"""Password-protected, single-instance evaluation service for Azure App Service."""
from .intake_limits import MAX_REQUEST_BYTES
import base64
import hmac
import os
from pathlib import Path
from flask import Flask, Response, jsonify, request, send_from_directory
import pandas as pd
from .dashboard import Dashboard, ROOT, FIELDS, CORE, synthetic_demo, validate_csv, export_review_csv


def create_app(dashboard=None):
    username = os.environ.get('ELIMU_USERNAME', 'emile')
    password = os.environ.get('ELIMU_PASSWORD', '')
    if len(password) < 20:
        raise RuntimeError('Set ELIMU_PASSWORD to a random secret of at least 20 characters.')
    dashboard = dashboard or Dashboard(database=os.environ.get('ELIMU_DATABASE', '/home/elimusentry/dashboard.sqlite3'))
    app = Flask(__name__, static_folder=None)
    app.config['MAX_CONTENT_LENGTH'] = MAX_REQUEST_BYTES

    @app.before_request
    def authorize():
        if request.path == '/healthz':
            return None
        auth = request.authorization
        if not auth or not hmac.compare_digest((auth.username or '').encode(), username.encode()) or not hmac.compare_digest((auth.password or '').encode(), password.encode()):
            return Response('Authentication required', 401, {'WWW-Authenticate': 'Basic realm="ElimuSentry evaluation"'})
        if request.method == 'POST' and request.headers.get('X-Review-Token') != dashboard.token:
            return jsonify(error='Reload the page to reconnect.'), 403

    @app.after_request
    def headers(response):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'"
        return response

    def csv_response(text, filename):
        return Response(text, mimetype='text/csv', headers={'Content-Disposition': f'attachment; filename="{filename}"'})

    @app.get('/healthz')
    def health():
        return jsonify(status='ok', model_loaded=True)

    @app.get('/')
    @app.get('/app.js')
    @app.get('/style.css')
    def assets():
        return send_from_directory(ROOT/'ui', {'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[request.path])

    @app.get('/api/config')
    def config():
        from .uwezo_demo import demo_available
        return jsonify(external_demo_available=demo_available(),token=dashboard.token, workspace='Hosted shared workspace', fields={k:dict(label=v[0], min=v[1], max=v[2]) for k,v in FIELDS.items()})

    @app.get('/api/cohorts')
    def cohorts():
        with dashboard.connect() as connection:
            rows=connection.execute('SELECT id,created,basis,demo FROM cohorts ORDER BY created DESC').fetchall()
        return jsonify([dict(id=r[0],created=r[1],basis=r[2],demo=bool(r[3])) for r in rows])

    @app.get('/api/cohort/<key>')
    def cohort(key):
        return jsonify(dashboard.cohort(key))

    @app.get('/api/evidence')
    def evidence():
        p=ROOT/'phase2_implementation'
        return jsonify(metrics=pd.read_csv(p/'selected_model_metrics.csv').fillna('').to_dict('records'), comparison=pd.read_csv(p/'temporal_precision_recall_f1.csv').to_dict('records'))

    @app.get('/template.csv')
    def template():
        return csv_response(','.join(['FPrimary','hhmid']+CORE)+'\n', 'ElimuSentry_Input_Template.csv')

    @app.get('/demo.csv')
    def demo_csv():
        return csv_response(synthetic_demo().to_csv(index=False), 'ElimuSentry_Synthetic_Demo.csv')

    @app.get('/api/uwezo-demo')
    def uwezo_demo():
        from .uwezo_demo import load_demo, demo_available
        if not demo_available():return jsonify(error='Optional external demonstration is disabled.'),404
        return jsonify(load_demo())

    @app.get('/uwezo-demo.csv')
    def uwezo_csv():
        from .uwezo_demo import DEMO_DIR, demo_available
        if not demo_available():return jsonify(error='Optional external demonstration is disabled.'),404
        return csv_response((DEMO_DIR/'Uwezo_TZ2017_demo.csv').read_text(encoding='utf-8'), 'Uwezo_TZ2017_demo.csv')

    @app.get('/processing.json')
    def processing_record():
        cohort=dashboard.cohort(request.args.get('cohort',''))
        response=jsonify(created=cohort['created'],quality=cohort['quality'],provenance=cohort['provenance'])
        response.headers['Content-Disposition']='attachment; filename=ElimuSentry_Processing_Record.json'
        return response

    @app.get('/export.csv')
    def export():
        q=request.args
        return csv_response(export_review_csv(dashboard.cohort(q.get('cohort','')), q.get('priority','all'), q.get('status','all'), q.get('search','')), 'ElimuSentry_Review_List.csv')

    @app.post('/api/archive')
    def archive_intake():
        from .archive_intake import inspect_archive
        return jsonify(inspect_archive(request.get_data(),request.args.get('member'),request.args.get('table')))

    @app.post('/api/document')
    def document_intake():
        from .document_intake import inspect_document
        return jsonify(inspect_document(request.get_data(),request.args.get('filename',''),request.args.get('table')))

    @app.post('/api/<action>')
    def mutate(action):
        data=request.get_json()
        if not isinstance(data,dict):raise ValueError('Send a JSON object.')
        if action=='compatibility':
            from .uwezo_demo import compatibility
            return jsonify(compatibility(data['csv']))
        if action=='inspect':
            from .data_intake import inspect_source
            return jsonify(inspect_source(data['csv']))
        if action=='preview': return jsonify(dashboard.prepare_upload(data)[2])
        if action=='score' and 'mapping' in data:
            frame,audit,preview=dashboard.prepare_upload(data)
            if data.get('confirmed') is not True or data.get('digest')!=preview['digest']:
                raise ValueError('Review and confirm the current data checks before scoring.')
            return jsonify(dashboard.create(frame,data['basis'],metadata=audit))
        if action=='demo': return jsonify(dashboard.create(synthetic_demo(),'2009_10',True))
        if action=='score': return jsonify(dashboard.create(validate_csv(data['csv']),data['basis']))
        if action=='review':
            dashboard.save_review(data['cohort'],data['child'],data['status'],data['note'])
            return jsonify(saved=True)
        if action=='delete':
            with dashboard.connect() as connection:
                connection.execute('DELETE FROM reviews WHERE cohort=?',(data['cohort'],))
                connection.execute('DELETE FROM cohorts WHERE id=?',(data['cohort'],))
            return jsonify(deleted=True)
        return jsonify(error='Not found'),404

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error='Request exceeds the 151 MB server request limit. Choose a file smaller than 25 MB.'),413

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    def invalid(error):
        return jsonify(error=str(error) if isinstance(error,ValueError) else 'A required request field is missing.'),400

    return app
