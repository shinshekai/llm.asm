# Windows 11 x64 • RTX 5090 Laptop GPU

Sm120Check is a local hardware diagnostic for the first operation of a dense
Q8_0 forward pass. It cannot load a GGUF, generate text or measure decode speed.
This experimental Windows path uses the NVIDIA Driver API in nvcuda.dll to
launch llm.asm SASS. It is separate from the project's zero-CUDA Linux engine.

## Run

Use a current NVIDIA Windows driver on an SM 12.0 GPU. Double-click Sm120Check.exe. The check starts automatically.
Select **Copy result** to copy the result to your clipboard.

Version 4 runs the GPU code in a separate process. The window reports the
last step and exit code if the worker dies, and stops waiting after 60 seconds.
It replaces the local report at `%LOCALAPPDATA%\Sm120Check\Result.txt` on
each run. If the window disappears, double-click **Open saved result.cmd**
to view the latest report without repeating the GPU test. The report stays
on this computer unless you choose to share it.

No administrator access, network, model, Python,
CUDA toolkit or Linux host is required. The executable is unsigned and has
only been cross-compiled and statically checked. Windows driver acceptance
and hardware correctness are unverified.

The first test runs an unmodified ptxas control that writes 1.0 to all 512
outputs. Three llm.asm checks follow, each with fresh buffers. First the GPU
copies the token ID to each output. Next it reads packed weights and scales
and returns the sign-extended weights. The last check runs the full embedding
operation. The report stops at the first failure. An error on module unload
cannot replace a prior synchronization error.

The app displays the first SM 12.0 GPU's name and driver-reported VRAM. It
uploads two synthetic rows in the dense engine's packed layout, selects row 1,
launches two blocks of 256 threads and checks all 512 FP32 values. A pass
requires exact agreement with signed byte weights times 16 distinct FP16
scales. Copy the text from the results box to record the outcome. A module
load, launch or copy error identifies the failing driver call.

## Build on Linux x86-64

Use GNU Make, binutils, NASM, Python 3.9+, ptxas 12.8.93, nvdisasm
(tested with 13.5.76) and .NET 8 SDK on PATH. From 00-engine/desktop/windows run

```sh
python3 package_kernel.py
python3 test_package.py
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true
```

The app lands under bin/Release/net8.0-windows/win-x64/publish.
The packager extracts k_embed_dequant from kernels_sm86.o assembled with
SASS_SM120. Version 2 stopped with Windows access violation 0xC0000005
while loading the modified module on a 5090 Laptop. The cause is unconfirmed.
Version 3 preserves the control's full ELF structure and alternate IR. It
changes only the native executable section, register count and exit offsets.
If the driver executes alternate IR, the control values fail the embedding
comparison. The module buffer remains in native memory through unload.

On a 5090 Laptop with driver API 13050, v3 passed the control and loaded
the embedding module, then reported CUDA error 715 during cleanup after
reaching synchronization. The original error was masked. Version 4 tests
a possible cause. It loads the CUDA global memory descriptor from constant
offset 0x358 into UR4, waits for scoreboard 1, and points the three loads
and one store at UR4. The Linux NVRM kernel uses URZ. The eight argument
loads still move from 0x160 to 0x380. Tests compare the executable section
with the original dense pack, check probe boundaries and verify that the
control's other ELF sections are preserved. Windows hardware results for
this change are pending.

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
