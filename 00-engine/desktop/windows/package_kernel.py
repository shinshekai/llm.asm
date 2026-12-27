"""Build the Windows SM120 diagnostic resource from llm.asm's dense pack."""
from pathlib import Path
import re
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
DENSE = HERE.parents[1] / "kernels/sm86/dense"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def kernel(tmp):
    obj = DENSE / "build/kernels_sm86.o"
    subprocess.run(["make", "-C", DENSE, "SASS_DEFINES=-DSASS_SM120",
                    "build/kernels_sm86.o"], check=True)
    symbols = subprocess.check_output(["nm", "-n", obj], text=True)
    offsets = {name: int(addr, 16) for addr, name in
               re.findall(r"^([0-9a-f]+) R (\w+)$", symbols, re.M)}
    raw = tmp / "pack"
    subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", obj, raw], check=True)
    code = bytearray(raw.read_bytes()[offsets["k_embed_dequant"]:offsets["k_rmsnorm"]])
    require(len(code) == 768, "review embedding layout")
    # CUDA supplies a global memory descriptor in c[0][0x358]. The direct
    # NVRM path uses URZ instead. Keep these ABI changes local to Windows.
    for pc in (0x120, 0x1b0, 0x1c0, 0x210):
        store = pc == 0x210
        opcode = struct.unpack_from("<H", code, pc)[0]
        field = pc + (8 if store else 4)
        require(opcode == (0x7986 if store else 0x7981) and code[field] == 255,
                "unexpected global memory operation")
        code[field] = 4
    return code


def build(tmp):
    code = kernel(tmp)
    source = (HERE / "reference.ptx").read_text()
    target = tmp / "embed.cubin"

    def compile_ptx(body):
        path = tmp / "reference.ptx"
        path.write_text(body)
        subprocess.run(["ptxas", "-arch=sm_120", path, "-o", target], check=True)
        return bytearray(target.read_bytes())

    reference = compile_ptx(source)
    # Keep all arguments live in the compiler-generated layout. Negating
    # the container's result makes alternate IR execution detectable.
    image = compile_ptx(source.replace("st.global.f32", "neg.f32 f,f;\nst.global.f32"))
    shoff, = struct.unpack_from("<Q", image, 40)
    size, count, strings = struct.unpack_from("<HHH", image, 58)
    require(size == 64 and count == 22, "expected ptxas 12.8.93 ELF layout")
    headers = [struct.unpack_from("<IIQQQQ", image, shoff + i*size) for i in range(count)]
    names = [image[headers[strings][4]+h[0]:].split(b"\0", 1)[0].decode() for h in headers]

    def section(name):
        start, length = headers[names.index(name)][4:]
        return memoryview(image)[start:start+length]

    require(len(section(".nv.constant0.embed")) == 0x3a0, "wrong parameter ABI")
    text = section(".text.embed")
    require(len(text) == 640, "unexpected compiler code size")
    template = bytes(text)
    info = section(".nv.info")
    require(bytes(info[:4]) == bytes.fromhex("042f0800"), "missing register count")
    func = section(".nv.info.embed")
    off = bytes(func).index(bytes.fromhex("041c0800"))
    require(struct.unpack_from("<II", func, off+4) == (0x60, 0x1d0), "unexpected exits")

    def save(name, exits):
        struct.pack_into("<II", func, off+4, *exits)
        target.write_bytes(image)
        asm = subprocess.check_output(["nvdisasm", target], text=True)
        slots = re.findall(r"/\*([0-9a-f]+)\*/[^\n]*\bEXIT ;", asm)
        require([int(x, 16) for x in slots] == list(exits), "unexpected exits")
        require("desc[URZ]" not in asm and asm.count("desc[UR4]") == 4
                and "FMUL R10, R10, R1" in asm, "incorrect embedding operation")
        (HERE / (name + ".cubin")).write_bytes(image)

    # Compatibility path: keep NVIDIA's indexing and address calculation.
    # Feed the original llm.asm conversion and scaling instructions from
    # R0/R4 (scoreboards 2/3), then store R10 at the compiler's R2:R3.
    require(template[0x140:0x150].hex() == "817900080400000000131e0c00a80e00"
            and template[0x150:0x160].hex() == "817904040400000000151e0c00e20e00",
            "unexpected compiler load registers or barriers")
    math = code[0x1e0:0x210]
    math[4], math[20] = 0, 4
    math[14] = (math[14] & 0x0f) | 0xc0
    text[0x190:0x1c0] = math
    text[0x1c4] = 10
    save("bridge", (0x60, 0x1d0))

    # Native path: preserve CUDA's stack initialization and load the three
    # device pointers and dimension/stride pair as four aligned 64-bit values.
    def wait(mask):
        return struct.pack("<QQ", 0x7918, 0x000fe80000000000 | (mask << 52))

    require(template[:16] == struct.pack("<QQ", 0x0000df00ff017b82, 0x000e220000000800),
            "unexpected stack initialization")
    require(template[0x70:0x80] == struct.pack("<QQ", 0x00006b00ff0477ac, 0x000e220008000a00),
            "unexpected descriptor load")
    body = template[:16] + wait(1) + template[0x70:0x80] + wait(1)
    body += code[:32]
    for i in range(4):
        low = ((0x380 + 8*i) // 4 << 40) | 0xff007b82 | ((2 + 2*i) << 16)
        body += struct.pack("<QQ", low, 0x000f640000000a00) + wait(32)
    body += code[0x120:0x240] + code[-16:] * 8
    text[:] = body
    struct.pack_into("<I", info, 8, 24)
    save("embed", (0x110, 0x1e0))
    (HERE / "reference.cubin").write_bytes(reference)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder))
