# llm.asm local chat for RTX 5090

This Linux x86-64 prototype uses Tk and a resident dense Qwen3 process on GPU 0.
The engine talks directly to the NVIDIA Linux driver. Use a current Blackwell-capable
driver with access to /dev/nvidia0 and /dev/nvidiactl. No HTTP server or CUDA toolkit
is needed to chat. Native Windows and WSL are unsupported by this launcher.

From the extracted bundle directory, or from 00-engine in a source checkout,
install Python 3.9+ with Tk (Debian/Ubuntu package python3-tk). For a source
checkout, build the binaries first with NASM, GNU Make and binutils.

```sh
make TARGET=nvidia-gb20x verify-static
```

Launch from the same directory.

```sh
python3 desktop/chat.py
```

Choose **Open GGUF** and select a trusted dense Qwen3 Q8_0 or Q4_K_M file.
Start with Qwen3-0.6B-Q8_0.gguf. Weights are separate. Each input is one
line of up to 4095 UTF-8 bytes. The session uses 8192 context tokens, FP16 KV
and up to 512 generated tokens per turn. **New chat** clears the context.
**Unload** stops generation and frees the GPU process. The transcript stays in
the window until another model opens or the window closes.

The separate bin/qwen35 CLI uses a different chat protocol. It is not connected
to this UI. The bundle was built from shinshekai/llm.asm at 6e0e457 with local
changes. Static checks and simulated chat passed. GPU output and performance
of the modified binaries still need testing.

## Validation from a source checkout

```sh
# Optional offline disassembly and latency audit with CUDA 13 nvdisasm
make TARGET=nvidia-gb20x verify-sass
# UI test with a simulated subprocess
xvfb-run -a python3 desktop/test_chat.py
# On a real RTX 5090
make -C kernels/sm86/dense SASS_DEFINES=-DSASS_SM120 test-hello
bin/asm-llm-gpu -m /path/to/Qwen3-0.6B-Q8_0.gguf --gpu 0 -p "What is the capital of France?" -n 32
```

The SM120 build pads router and attention dependencies and gives packed FP16
values five cycles before stores in DeltaNet. Store timing is conservative.
Compare generated token IDs and throughput with the original build on your
hardware before relying on the Qwen3.5 changes.
