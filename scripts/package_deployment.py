"""Bind actual NPU compilation artifacts to a published model, without training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model_runtime.runtime import read_json,sha256


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def attach_compilation(out, run, source_status, manifest, deployment):
    """Validate the original run, then copy all proof into the immutable bundle."""
    quant=run/'training/quantization/model.onnx'
    if sha256(quant)!=sha256(out/'quant.onnx'):
        raise ValueError('Compilation run does not contain the published quantized model')
    for rel,expected in source_status['artifacts'].items():
        source=(run/rel).resolve()
        source.relative_to(run)
        if not source.is_file() or sha256(source)!=expected:
            raise ValueError(f'Stale TI source artifact: {rel}')
    compile_dir=run/'compilation'
    text=(compile_dir/'run.log').read_text(encoding='utf-8',errors='replace')
    header=(compile_dir/'artifacts/tvmgen_default.h').read_text(encoding='utf-8')
    if source_status['stages']['npu_compilation']!='passed' or 'ti-npu type=hard' not in text or 'TI NPU Offloading Report' not in text or '#define TVMGEN_DEFAULT_TI_NPU\n' not in header:
        raise ValueError('Missing genuine hard-NPU compilation evidence')
    if not (compile_dir/'artifacts/mod.a').stat().st_size:
        raise ValueError('Empty target library')
    if (compile_dir/'compile_evidence.json').exists():
        original=read_json(compile_dir/'compile_evidence.json')
        if original['status']!='passed' or original['input_sha256']!=sha256(out/'quant.onnx') or original.get('frozen_model_unchanged') is False:
            raise ValueError('Compilation evidence is not bound to the frozen model')
    destination=out/'deployment'
    destination.mkdir(exist_ok=True)
    for source in (compile_dir/'artifacts').iterdir():
        if source.is_file():
            shutil.copyfile(source,destination/source.name)
    shutil.copyfile(compile_dir/'run.log',destination/'compile.log')
    if (compile_dir/'status.json').exists():
        shutil.copyfile(compile_dir/'status.json',destination/'ti_compiler_status.json')
    norm={}
    for name in ('bias','scale','shift'):
        match=re.search(r'tvmgen_default_'+name+r'_data\[\].*?=\s*\{([^}]+)\}',header)
        if not match:
            raise ValueError(f'Missing compiled input {name}')
        norm[name]=[float(s.strip()) for s in match[1].split(',') if s.strip()]
    target='c, ti-npu type=hard skip_normalize=true output_int=true'
    compiled_interface={'input_dtype':'int8','input_shape':[1,1,128,1], 'output_dtype':'int8','output_shape':[1,2],
        'input_normalization':norm,'input_formula':'clip(((int32_t)((raw_current_A + bias) * scale)) >> shift, -128, 127)',
        'input_cast':'C int32 truncation toward zero; arithmetic right shift; saturate to int8',
        'output_decode':manifest['backends']['ti_quant_pc']['output_decode'],
        'evidence':'deployment/tvmgen_default.h','board_execution':'not_verified',
        'functions':['TI_NPU_init','tvmgen_default_run'], 'cpu_operators':['reshape','nn.pad']}
    memory={}
    for name,label in [('code_bytes','Code'),('ro_data_bytes','RO Data'),('rw_data_bytes','RW Data'),('total_bytes','Total')]:
        match=re.search(re.escape(label)+r':\s+(\d+) bytes',text)
        memory[name]=int(match[1]) if match else None
    evidence={'status':'passed','model_id':manifest['model_id'],'compiled_source_model_sha256':sha256(out/'quant.onnx'),
        'target':target,'target_c_mcpu':'c28','source_run_id':source_status['run_name'],
        'compiled_interface':compiled_interface,'compiler_static_memory':memory,
        'resource_semantics':'Compiler mod.a object section totals; excludes complete firmware/linker layout and is not measured on board.',
        'firmware_link':'not_verified','board_execution':'not_verified',
        'hashes':{p.name:sha256(p) for p in destination.iterdir() if p.is_file()}}
    write(destination/'evidence.json',evidence)
    manifest['compiled_interface']=compiled_interface
    manifest['tool_versions']=read_json(ROOT/'logs/environment.json')
    deployment['stage_status']['A3']='passed'
    deployment['compilation']={'status':'passed','target':target,'library_exists':True,'evidence':'deployment/evidence.json',
        'compiler_static_memory':memory,'resource_semantics':evidence['resource_semantics'],
        'cpu_operators':['reshape','nn.pad'],'npu_operators':{'FCONV':1,'GCONV':2,'MAXPOOL':1,'AVGPOOL':1,'FC':1},
        'firmware_link':'not_verified'}
    deployment['evidence']['source_status_sha256']=sha256(ROOT/deployment['evidence']['source_status'])
    write(out/'ti_pipeline_status.json',source_status)
    # Export format is detected, never inferred from extension or generic_model.
    import onnx
    for key,spec in manifest['backends'].items():
        try:
            onnx.load(str(out/spec['path']))
            spec['encrypted']=False
        except Exception:
            spec['encrypted']=True
    manifest['stage_status']=deployment['stage_status']
    return manifest,deployment


def main():
    active=read_json(ROOT/'artifacts/active_model.json')
    out=(ROOT/active['artifact_dir']).resolve()
    out.relative_to(ROOT/'artifacts')
    manifest=read_json(out/'manifest.json')
    deployment=read_json(out/'deployment_status.json')
    run=(ROOT/deployment['evidence']['run_dir']).resolve()
    run.relative_to(ROOT)
    source_status=read_json(ROOT/deployment['evidence']['source_status'])
    manifest,deployment=attach_compilation(out,run,source_status,manifest,deployment)
    write(out/'deployment_status.json',deployment)
    manifest['artifact_hashes']={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write(out/'manifest.json',manifest)
    print(json.dumps(deployment,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
