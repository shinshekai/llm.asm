# Windows 11 x64 • RTX 5090 Laptop GPU

Sm120Check is a local hardware diagnostic for the first operation of a dense
Q8_0 forward pass. It cannot load a GGUF, generate text or measure decode speed.
This experimental Windows path uses the NVIDIA Driver API in nvcuda.dll to
launch llm.asm SASS. It is separate from the project's zero-CUDA Linux engine.

## Run

Use a current NVIDIA Windows driver on an SM 12.0 GPU. Double-click Sm120Check.exe. The check starts automatically.
Select **Copy result** to copy the result to your clipboard.

Version 5 runs the entire comparison automatically. Each worker has its own
process and GPU context. The report is saved under
`%LOCALAPPDATA%\Sm120Check\Result.txt`. Open saved result.cmd displays it
without running the check again. No administrator access, network connection,
model or toolkit is required. The Windows binary is unsigned.

## Reading the result

1. NVIDIA reference runs the same Q8_0 embedding calculation as the engine.
   The old constant-output control never read the token or weights.
2. Embedding check passed means the native llm.asm path matched the CPU.
   Its Windows entry loads the three pointers and the dimension/stride pair
   using aligned LDC.64 instructions. The original NASM kernel supplies the
   indexing, data reads, conversion, scaling and output store. Memory operations
   use the CUDA descriptor in UR4.
3. If the native path fails, compatibility mode runs in a fresh process.
   NVIDIA-compiled instructions handle address calculation and memory access.
   The three conversion and scaling instructions come from llm.asm, adjusted
   for the compiler's register assignments and scoreboard waits. A compatibility
   pass does not establish native addressing correctness or inference speed.

Each path checks 512 and 1536 values using different token indices, strides,
signed weights and FP16 scales. It also checks 64 bytes past each output.
The reference must pass before the app runs either modified kernel.

## Failure history and sources

On a 5090 Laptop with driver API 13050 the v4 constant-output control passed
and the token access probe failed at synchronization with error 700. The
specific failing instruction remains unknown. NVIDIA documents that this
error invalidates the process. Reusing that context would invalidate later
results. See [CUDA result codes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html)
and [kernel launch parameters](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html).
The Windows launch passes one pointer to a pinned 32-byte argument block
as declared by reference.ptx. The packager uses a sign-inverted template
so executing alternate compiler IR cannot falsely pass the assembly check.

## Build on Linux x86-64

Use GNU Make, binutils, NASM, Python 3.9+, ptxas 12.8.93, nvdisasm
(tested with 13.5.76) and .NET 8 SDK on PATH. From 00-engine/desktop/windows run

```sh
python3 package_kernel.py
python3 test_package.py
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true
```

The app lands under bin/Release/net8.0-windows/win-x64/publish.
The packager extracts k_embed_dequant from the SM120 dense object.
Tests check the original reference, container metadata, register changes,
the native instruction sequence and the compatibility arithmetic.
Hardware validation of version 5 is pending.

## What remains for local Windows inference

The Linux 24 GB GB203M measurements in PORTING_SM120.md section 5 cover
bin/qwen35. This diagnostic exercises the dense kernel pack. It does not
validate the hybrid model or transfer those measurements to Windows.

* Linux kernels/sm86/dense/nvrm.asm allocates GPU memory through NVRM/UVM,
  converts QMDs to v5, submits GPFIFO work and waits on GPU fences.
  Windows WDDM and WSL do not provide the same device files and ioctls.
* Port the host file mapping, GGUF loading, tokenizer, memory management and
  synchronization. Validate each kernel's parameter layout, shared memory,
  barriers and register metadata before adding it to a Windows graph.
* In kernels/sm86/qwen35-moe/host_graph.asm, decode_step_and_head links
  decode and greedy selection into one submission. Prototype a reusable
  driver graph and measure synchronization and launch overhead against that
  path. Per-operation launches are insufficient evidence of throughput.
* Compare greedy token IDs, time to first token, prefill and decode separately
  using the same weights, context, KV precision, MTP mode and laptop power
  limits. Start at 4096 tokens. The documented 35B Q4_K_M Linux run cannot
  fit 65536 tokens in 24 GB. Windows display memory reduces available space.
