import json, os, time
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
