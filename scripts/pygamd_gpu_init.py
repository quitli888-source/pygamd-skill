"""
pygamd GPU初始化模块 - 为RTX 5070 + CUDA 13.2 + numba 0.65.1提供兼容性补丁
在导入pygamd之前调用 init_gpu() 即可。
"""
import os, ctypes

def init_gpu(cuda_base=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2'):
    """初始化GPU环境，返回True表示成功"""
    
    # 1. 设置环境变量
    os.environ['PATH'] = f"{cuda_base}\\bin;{cuda_base}\\bin\\x64;{cuda_base}\\nvvm\\bin\\x64;" + os.environ['PATH']
    os.environ['CUDA_HOME'] = cuda_base
    os.environ['CUDA_PATH'] = cuda_base
    os.environ['NUMBAPRO_LIBDEVICE'] = f"{cuda_base}\\nvvm\\libdevice\\libdevice.10.bc"
    os.environ['NUMBAPRO_NVVM'] = f"{cuda_base}\\nvvm\\bin\\x64\\nvvm.dll"
    
    # 2. 预加载CUDA DLLs
    for dll in [
        f'{cuda_base}\\bin\\x64\\cudart64_13.dll',
        f'{cuda_base}\\nvvm\\bin\\x64\\nvvm.dll',
        f'{cuda_base}\\bin\\x64\\nvrtc64_130_0.dll',
    ]:
        if os.path.exists(dll):
            ctypes.CDLL(dll)
    
    # 3. Monkey-patch numba for CUDA 13.2
    import numba.cuda.cudadrv.nvvm as nvvm
    
    # 添加CUDA 13.2到支持列表
    nvvm.CTK_SUPPORTED[(13, 2)] = ((5, 0), (12, 0))
    
    # Patch runtime to find cudart
    from numba.cuda.cudadrv import runtime as rt_mod
    _orig_init = rt_mod.Runtime.__init__
    def _patched_init(self):
        try:
            self._dll = ctypes.CDLL(f'{cuda_base}\\bin\\x64\\cudart64_13.dll')
        except:
            self._dll = None
    rt_mod.Runtime.__init__ = _patched_init
    
    # Patch supported CCs to include SM 12.0
    _orig_ccs = nvvm.get_supported_ccs
    def _patched_ccs():
        try:
            ccs = _orig_ccs()
            if ccs and (12, 0) not in ccs:
                ccs = tuple(sorted(set(ccs + ((12, 0),))))
            return ccs if ccs else ((5,0),(6,0),(7,0),(7,5),(8,0),(8,6),(8,7),(8,9),(9,0),(10,0),(12,0))
        except:
            return ((5,0),(6,0),(7,0),(7,5),(8,0),(8,6),(8,7),(8,9),(9,0),(10,0),(12,0))
    nvvm.get_supported_ccs = _patched_ccs
    
    # Patch libdevice loading
    libdevice_path = f"{cuda_base}\\nvvm\\libdevice\\libdevice.10.bc"
    nvvm.open_libdevice = lambda: open(libdevice_path, 'rb').read()
    if hasattr(nvvm, 'get_libdevice'):
        nvvm.get_libdevice = lambda: libdevice_path if os.path.exists(libdevice_path) else None
    
    # Patch nvrtc
    try:
        from numba.cuda.cudadrv import nvrtc as nvrtc_mod
        nvrtc_mod.NVRTC_LIB = ctypes.CDLL(f'{cuda_base}\\bin\\x64\\nvrtc64_130_0.dll')
    except:
        pass
    
    # 4. Verify
    from numba import cuda
    if cuda.is_available():
        gpu_name = cuda.gpus[0].name
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode()
        print(f"GPU初始化成功: {gpu_name}")
        return True
    else:
        print("GPU初始化失败: CUDA不可用")
        return False

if __name__ == '__main__':
    init_gpu()
