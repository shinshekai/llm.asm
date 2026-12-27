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
    # Change only the eight LDC constant offsets, from NVRM to driver ABI.
    for i in range(8):
        pc = 32 + i * 32
        word, = struct.unpack_from("<Q", code, pc)
        require(word & 0xfff == 0xb82 and (word >> 40) & 0x3fff == 0x58 + i,
                "unexpected SM120 argument load")
        struct.pack_into("<Q", code, pc, word + ((0x380 - 0x160) // 4 << 40))
    return code


def build(tmp):
    code = kernel(tmp)
    # The unmodified control writes 1.0 to each output. Repeated volatile
    # stores reserve the text size needed for the native embedding kernel.
    # The distinct result also identifies drivers that select alternate IR.
    ptx = tmp / "control.ptx"
    ptx.write_text(""".version 8.7
.target sm_120
.address_size 64
.visible .entry embed(.param .align 8 .b8 args[32]) {
.reg .pred skip;
.reg .b64 p;
.reg .b32 a, b;
ld.param.u64 p,[args+8];
mov.u32 a,%tid.x;
mov.u32 b,%ctaid.x;
mad.lo.u32 a,b,256,a;
ld.param.u32 b,[args+24];
setp.ge.u32 skip,a,b;
@skip exit;
mad.wide.u32 p,a,4,p;
mov.u32 b,0x3f800000;
""" + "st.volatile.global.u32 [p],b;\n" * 40 + "ret;\n}\n")
    target = tmp / "embed.cubin"
    subprocess.run(["ptxas", "-arch=sm_120", ptx, "-o", target], check=True)
    image = bytearray(target.read_bytes())
    shoff, = struct.unpack_from("<Q", image, 40)
    size, count, strings = struct.unpack_from("<HHH", image, 58)
    require(size == 64 and count == 22, "expected ptxas 12.8.93 ELF layout")
    headers = [struct.unpack_from("<IIQQQQ", image, shoff + i*size) for i in range(count)]
    names = [image[headers[strings][4]+h[0]:].split(b"\0", 1)[0].decode() for h in headers]

    def section(name):
        start, length = headers[names.index(name)][4:]
        return memoryview(image)[start:start+length]

    # Keep the entire section table and the alternate compiler IR intact.
    # Only the native text, register count and two exit offsets differ.
    control = bytes(image)
    require(len(section(".nv.constant0.embed")) == 0x3a0, "wrong parameter ABI")
    info = section(".nv.info")
    require(bytes(info[:4]) == bytes.fromhex("042f0800"), "missing register count")
    struct.pack_into("<I", info, 8, 24)
    func = section(".nv.info.embed")
    off = bytes(func).index(bytes.fromhex("041c0800"))
    struct.pack_into("<II", func, off+4, 0x150, 0x220)
    text = section(".text.embed")
    require(len(text) == 1024, "unexpected text size")
    text[:] = code + code[-16:] * 16
    target.write_bytes(image)
    asm = subprocess.check_output(["nvdisasm", target], text=True)
    require(re.findall(r"/\*([0-9a-f]+)\*/[^\n]*\bEXIT ;", asm) == ["0150", "0220"],
            "unexpected kernel exits")
    require("STG.E" in asm and "c[0x0][0x39c]" in asm, "missing store or arguments")
    (HERE / "control.cubin").write_bytes(control)
    (HERE / "embed.cubin").write_bytes(image)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder))
