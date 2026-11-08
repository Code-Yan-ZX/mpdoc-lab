"""One bounded CPU-only FlashInfer sampling compile/load; isolated write paths."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ART = Path('/home/yzx/doct/artifacts/T057')
WORK = ART/'compiler_preflight'/'release'
PYTHON = ART/'venv/bin/python'
SITE = Path('/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    receipt_path=ART/'compiler_preflight_receipt.json'
    assert WORK.exists() and not receipt_path.exists(), 'Explicit continuation requires retained workspace and archived prior receipt'
    WORK.mkdir(exist_ok=True)
    for n in ['tmp','xdg','torch_extensions']: (WORK/n).mkdir(exist_ok=True)
    child=WORK/'child.py'
    child.write_text('''import json, os, time
from pathlib import Path
print(json.dumps({'event':'child_started','unix':time.time(),'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES']}),flush=True)
import torch
assert not torch.cuda.is_initialized()
from flashinfer.jit.sampling import gen_sampling_module
from flashinfer.jit import env as jit_env
from flashinfer.jit.cpp_ext import get_cuda_path,get_cuda_version
spec=gen_sampling_module()
root=Path(os.environ['FLASHINFER_WORKSPACE_BASE']).resolve()
assert not spec.is_aot, 'An AOT artifact would bypass the requested real JIT compile'
print(json.dumps({'event':'continuation_existing_compiled_artifact','exists':spec.is_compiled}),flush=True)
assert Path(spec.jit_library_path).resolve().is_relative_to(root)
assert Path(spec.lock_path).resolve().is_relative_to(root)
print(json.dumps({'event':'compile_begin','unix':time.time(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'toolkit_path':get_cuda_path(),'toolkit_version':str(get_cuda_version()),'spec_type':type(spec).__name__,'module_name':spec.name,'library_path':str(spec.jit_library_path),'jit_directory':str(jit_env.FLASHINFER_JIT_DIR),'lock_path':str(spec.lock_path)}),flush=True)
module=spec.build_and_load()
assert not torch.cuda.is_initialized(), 'CUDA context was initialized unexpectedly'
assert spec.jit_library_path.exists()
print(json.dumps({'event':'build_and_load_pass','unix':time.time(),'module_type':type(module).__name__,'library_path':str(spec.jit_library_path),'torch_cuda_initialized':torch.cuda.is_initialized(),'gpu_kernel_calls':0,'model_calls':0}),flush=True)
''')
    # Exact, complete child environment is recorded. No credential-bearing inherited
    # variables are needed for compilation, and HOME retains its existing value.
    env={k:os.environ[k] for k in ['PATH','HOME','USER','LOGNAME','LANG','LC_ALL','TZ'] if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='',CUDA_HOME='/usr/local/cuda-12.9',CUDA_PATH='/usr/local/cuda-12.9',
        CUDACXX='/usr/local/cuda-12.9/bin/nvcc',
        LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else ''),
        FLASHINFER_WORKSPACE_BASE=str(WORK),FLASHINFER_CUDA_ARCH_LIST='8.9',MAX_JOBS='2',
        FLASHINFER_JIT_DEBUG='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
        TMPDIR=str(WORK/'tmp'),XDG_CACHE_HOME=str(WORK/'xdg'),TORCH_EXTENSIONS_DIR=str(WORK/'torch_extensions'),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cmd=[str(PYTHON),'-u',str(child)]
    begun=time.time(); log=WORK/'continuation_stdout_stderr.log'
    original_deadline=begun+300
    remaining=300
    config=dict(command=cmd,environment=env,cwd=str(WORK),started_unix=begun,deadline_unix=original_deadline,
                timeout_seconds=remaining,network_credentials_inherited=False)
    (WORK/'continuation_launch.json').write_text(json.dumps(config,indent=2)+'\n')
    timed_out=False
    with log.open('wb') as f:
        p=subprocess.Popen(cmd,cwd=WORK,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out=True
            os.killpg(p.pid,signal.SIGKILL)
            p.wait(timeout=10)
    finished=time.time()
    output=log.read_text(errors='replace')
    events=[]
    for line in output.splitlines():
        try:v=json.loads(line)
        except json.JSONDecodeError:continue
        if isinstance(v,dict) and 'event' in v:events.append(v)
    passed=p.returncode==0 and any(x['event']=='build_and_load_pass' for x in events)
    files=[]
    for path in sorted(WORK.rglob('*')):
        if path.is_file():files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    source_paths=[Path(__file__),SITE/'torch/version.py',SITE/'flashinfer/compilation_context.py']
    source_paths += [SITE/'flashinfer/jit'/n for n in ['sampling.py','core.py','cpp_ext.py','env.py']]
    source_paths += [SITE/'flashinfer/data/csrc'/n for n in ['sampling.cu','renorm.cu','flashinfer_sampling_binding.cu']]
    source_paths += [Path('/usr/local/cuda-12.9/bin/nvcc')]
    receipt=dict(status='PASS_CPU_COMPILE_AND_LOAD' if passed else ('TIMEOUT' if timed_out else 'FAILED'),
        **config,finished_unix=finished,elapsed_seconds=finished-begun,pid=p.pid,returncode=p.returncode,timed_out=timed_out,
        stdout_stderr_path=str(log),stdout_stderr_sha256=sha(log),stdout_stderr=output,events=events,
        files=files,source_sha256={str(q):sha(q) for q in source_paths},
        toolkit_nvcc_version=subprocess.check_output(['/usr/local/cuda-12.9/bin/nvcc','--version'],text=True),
        scope='Actual FlashInfer gen_sampling_module().build_and_load(), explicit sm89 target (legal env value 8.9), no model load or GPU kernel execution.',
        shared_environment_or_cache_modified=False,model_calls=0,judge_calls=0,gpu_services_started=0,
        limitation='CPU compile/load does not exercise GPU kernels, vLLM service initialization, model memory, or inference correctness.')
    receipt['prior_debug_attempt_receipt']=str(ART/'compiler_preflight_debug_attempt_receipt.json')
    receipt['prior_debug_attempt_receipt_sha256']=sha(ART/'compiler_preflight_debug_attempt_receipt.json')
    receipt['auditor_setting_correction']='Removed FLASHINFER_JIT_VERBOSE and explicitly set FLASHINFER_JIT_DEBUG=0 to retain original -DNDEBUG/-O3; first debug compile stopped and fully retained.'
    receipt['continuation_deadline_unix']=original_deadline
    receipt['prior_release_attempt_receipt']=str(ART/'compiler_preflight_release_initial_receipt.json')
    receipt['prior_release_attempt_receipt_sha256']=sha(ART/'compiler_preflight_release_initial_receipt.json')
    receipt['continuation_authorization']='Parent explicitly authorized one additional at-most-300-second CPU O3/DEBUG0 continuation after the initial release attempt exhausted its 95-second remainder; scientific and service absolute deadlines unchanged.'
    receipt['scientific_plan_or_service_budget_changed']=False
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ['status','elapsed_seconds','returncode','timed_out']}|{'receipt':str(receipt_path)}),flush=True)


if __name__=='__main__':main()
