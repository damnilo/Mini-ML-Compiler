import ctypes
import hashlib

import torch

from mlc.codegen.cuda_codegen import emit_kernel

cache = {}
_context = None
BLOCK = 256


def run_group(graph, group, tensors):

    source = emit_kernel(graph, group)
    key = hashlib.sha256(source.encode("utf-8")).hexdigest()
    function = cache.get(key)
    if function is None:
        function = _load(source)
        cache[key] = function

    name, slots = _signature(source)
    arguments = []
    types = []
    allocated = []
    outputs = []

    try:
        for kind, slot_name, dtype in slots:
            if kind == "in":
                if slot_name not in tensors:
                    raise ValueError(f"missing tensor {slot_name}")
                host = _host(tensors[slot_name], dtype)
                pointer = _check(driver.cuMemAlloc(_nbytes(host)))
                allocated.append(pointer)
                _check(driver.cuMemcpyHtoD(pointer, host.data_ptr(), _nbytes(host)))
                arguments.append(pointer)
                types.append(None)
            elif kind == "out":
                shape = group[0].output.type.shape
                host = torch.empty(shape, dtype=_torch_dtype(dtype))
                pointer = _check(driver.cuMemAlloc(_nbytes(host)))
                allocated.append(pointer)
                arguments.append(pointer)
                types.append(None)
                outputs.append((slot_name, host, pointer, dtype, shape))
            else:
                count = 1
                for dim in group[0].output.type.shape:
                    count *= dim
                arguments.append(ctypes.c_int(count))
                types.append(ctypes.c_int)

        blocks = (arguments[-1].value + BLOCK - 1) // BLOCK
        _check(driver.cuLaunchKernel(
            function,
            blocks, 1, 1,
            BLOCK, 1, 1,
            0,
            0,
            (tuple(arguments), tuple(types)),
            0,
        ))
        _check(driver.cuCtxSynchronize())

        result = []
        for slot_name, host, pointer, dtype, shape in outputs:
            _check(driver.cuMemcpyDtoH(host.data_ptr(), pointer, _nbytes(host)))
            result.append(host)
    finally:
        for pointer in allocated:
            driver.cuMemFree(pointer)

    if len(result) == 1:
        return result[0]
    return tuple(result)


def _load(source):

    _ensure_context()
    device = _check(driver.cuDeviceGet(0))
    major = _check(driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        device,
    ))
    minor = _check(driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        device,
    ))
    program = _check(nvrtc.nvrtcCreateProgram(source.encode("utf-8"), b"kernel.cu", 0, [], []))
    options = [bytes(f"--gpu-architecture=compute_{major}{minor}", "ascii")]
    compiled = nvrtc.nvrtcCompileProgram(program, len(options), options)
    err = compiled[0] if isinstance(compiled, tuple) else compiled
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        size = _check(nvrtc.nvrtcGetProgramLogSize(program))
        log = b" " * size
        _check(nvrtc.nvrtcGetProgramLog(program, log))
        raise RuntimeError(log.decode().strip())

    size = _check(nvrtc.nvrtcGetPTXSize(program))
    ptx = b" " * size
    _check(nvrtc.nvrtcGetPTX(program, ptx))
    module = _check(driver.cuModuleLoadData(ctypes.create_string_buffer(ptx)))
    kernel_name = source.split("void ", 1)[1].split("(", 1)[0].strip().encode()
    return _check(driver.cuModuleGetFunction(module, kernel_name))


def _ensure_context():

    global _context, driver, nvrtc
    try:
        from cuda.bindings import driver as cuda_driver
        from cuda.bindings import nvrtc as cuda_nvrtc
    except ModuleNotFoundError as error:
        raise RuntimeError("CUDA Python is not installed") from error

    driver = cuda_driver
    nvrtc = cuda_nvrtc
    if _context is None:
        _check(driver.cuInit(0))
        device = _check(driver.cuDeviceGet(0))
        _context = _check(driver.cuCtxCreate(0, device))
    else:
        _check(driver.cuCtxSetCurrent(_context))


def _signature(source):

    header = source.split("void ", 1)[1]
    name, rest = header.split("(", 1)
    slots = []
    for param in rest.split(")", 1)[0].split(","):
        param = param.strip()
        if param == "int n":
            slots.append(("n", "n", None))
            continue
        dtype = "bool" if "bool" in param else "float32"
        slot_name = param.split()[-1]
        if slot_name.endswith("_in"):
            slots.append(("in", slot_name[:-3], dtype))
        elif slot_name.endswith("_out"):
            slots.append(("out", slot_name[:-4], dtype))
        else:
            raise ValueError(f"cannot read kernel parameter {param}")
    return name.strip(), slots


def _host(tensor, dtype):

    if dtype == "float32":
        tensor = tensor.detach().to(dtype=torch.float32)
    elif dtype == "bool":
        tensor = tensor.detach().to(dtype=torch.bool)
    else:
        raise ValueError(f"cannot copy {dtype}")
    return tensor.detach().to(dtype=tensor.dtype).contiguous().cpu()


def _torch_dtype(dtype):

    if dtype == "float32":
        return torch.float32
    if dtype == "bool":
        return torch.bool
    raise ValueError(f"cannot copy {dtype}")


def _nbytes(tensor):

    return tensor.numel() * tensor.element_size()


def _check(result):

    if not isinstance(result, tuple):
        result = (result,)
    err = result[0]
    if type(err).__name__ == "nvrtcResult":
        ok = err == nvrtc.nvrtcResult.NVRTC_SUCCESS
    else:
        ok = err == driver.CUresult.CUDA_SUCCESS
    if not ok:
        raise RuntimeError(str(err))
    if len(result) == 2:
        return result[1]
    if len(result) > 2:
        return result[1:]
    return None
