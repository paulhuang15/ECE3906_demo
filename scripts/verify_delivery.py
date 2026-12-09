"""Exercise real HTTP prediction/import against the published TI golden vectors."""
from __future__ import annotations
import base64
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
from model_runtime.runtime import Runtime, read_json, sha256
from serve import create_server


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    runtime = Runtime(ROOT)
    require(all(runtime.deployment_status["stage_status"].get(key)=="passed" for key in ("A1","A2","A5")),
            "Training, quantization and independent discrimination evidence must pass before delivery acceptance")
    directory = runtime.artifact_dir
    before = {p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file()}
    server = create_server(port=0,root=ROOT,runtime=runtime)
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    checks = []
    def request(path,body=None,expected=200):
        payload = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base+path,data=payload,headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req,timeout=60) as response:
                code, raw = response.status,response.read()
        except urllib.error.HTTPError as error:
            code, raw = error.code,error.read()
        require(code==expected, (path,code,raw[:300]))
        return json.loads(raw)
    try:
        for path in ("/api/data","/api/report","/api/backends","/api/deployment","/api/manifest","/api/health"):
            request(path)
            checks.append({"check":path,"status":"passed"})
        golden = read_json(directory/"golden_vectors/vectors.json")
        for vector in golden['vectors']:
            for backend in ('ti_quant_pc','ti_float_pc'):
                result = request('/api/predict',{'current_A':vector['current_A'],'sample_rate_hz':100,
                                               'backend':backend,'end_index':vector['end_index']})
                if 'prediction' in result:
                    result = result['prediction']
                require(result['raw_output']==vector[backend]['raw_output'], (vector['run_id'],backend,result))
                require(result['class_name']==vector[backend]['class_name'], 'Golden class mismatch')
            stream = io.StringIO()
            writer = csv.writer(stream)
            writer.writerow(['time','current_A'])
            writer.writerows((i/100,value) for i,value in enumerate(vector['current_A']))
            body = {'filename':'golden.csv','content_base64':base64.b64encode(stream.getvalue().encode()).decode(),
                    'time_column':0,'current_column':1,'backend':'ti_quant_pc'}
            preview = request('/api/import/preview',body)
            result = request('/api/import/run',body)
            require(result['record']['label'] is None, 'Imported data incorrectly has a label')
            require(result['record']['predictions'][0]['raw_output']==vector['ti_quant_pc']['raw_output'], result)
        checks.append({'check':'golden_vs_runtime_vs_HTTP_vs_two_column_import','status':'passed','vectors':len(golden['vectors']),
                       'comparison':'exact raw outputs; same float32 inputs; quant integer logits decoded by verified affine scale'})
        request('/api/predict',{'current_A':[0]*127,'backend':'ti_quant_pc'},expected=400)
        request('/api/predict',{'current_A':[0]*128,'sample_rate_hz':200,'backend':'ti_quant_pc'},expected=400)
        checks.append({'check':'invalid_length_and_sampling_rate_rejected','status':'passed'})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    after = {p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file()}
    require(before==after, 'Ordinary startup/API access modified published artifacts')
    checks.append({'check':'ordinary_service_startup_and_requests_do_not_modify_artifacts','status':'passed'})
    verification = {'model_id':runtime.manifest['model_id'],'created_at':datetime.now(timezone.utc).isoformat(),
                    'status':'passed','checks':checks,'model_hashes':{k:v for k,v in before.items() if k.endswith('.onnx')},
                    'board_execution':'not_verified'}
    write(directory/'verification.json',verification)
    deployment = read_json(directory/'deployment_status.json')
    for key in ('A4','A6','A7'):
        deployment['stage_status'][key]='passed'
    deployment['evidence']['integration_verification']='verification.json'
    write(directory/'deployment_status.json',deployment)
    manifest = read_json(directory/'manifest.json')
    manifest['stage_status']=deployment['stage_status']
    manifest['artifact_hashes']={p.relative_to(directory).as_posix():sha256(p) for p in directory.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write(directory/'manifest.json',manifest)
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
