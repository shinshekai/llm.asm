"""Check Windows SM120 images against the assembler and ptxas independently."""
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from package_kernel import DENSE, HERE


def sections(image):
    base, = struct.unpack_from("<Q", image, 40)
    size, count, strings = struct.unpack_from("<HHH", image, 58)
    headers = [struct.unpack_from("<IIQQQQ", image, base+i*size) for i in range(count)]
    table = headers[strings][4]
    return {image[table+h[0]:].split(b"\0", 1)[0].decode(): h[4:] for h in headers}


def read(image, key):
    start, length = sections(image)[key]
    return image[start:start+length]


class KernelImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "kernel"
            subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata",
                            DENSE / "build/kernels_sm86.o", raw], check=True)
            cls.pack = raw.read_bytes()[:768]
            src = Path(folder) / "reference.ptx"
            original = (HERE / "reference.ptx").read_text()
            for name, body in [("reference", original), ("template", original.replace(
                    "st.global.f32", "neg.f32 f,f;\nst.global.f32"))]:
                src.write_text(body)
                subprocess.run(["ptxas", "-arch=sm_120", src, "-o", raw], check=True)
                setattr(cls, name, raw.read_bytes())

    def test_reference(self):
        self.assertEqual((HERE / "reference.cubin").read_bytes(), self.reference)

    def test_container(self):
        for name in ("bridge", "embed"):
            image = (HERE / (name + ".cubin")).read_bytes()
            expected = bytearray(self.template)
            offsets = sections(expected)
            self.assertEqual(len(offsets), 22)
            self.assertIn(".nv.capmerc.text.embed", offsets)
            text, size = offsets[".text.embed"]
            expected[text:text+size] = image[text:text+size]
            if name == "embed":
                struct.pack_into("<I", expected, offsets[".nv.info"][0]+8, 24)
                func, length = offsets[".nv.info.embed"]
                exits = expected.index(bytes.fromhex("041c0800"), func, func+length)
                struct.pack_into("<II", expected, exits+4, 0x110, 0x1e0)
            self.assertEqual(image, expected)

    def test_native(self):
        text = read((HERE / "embed.cubin").read_bytes(), ".text.embed")
        ref = read(self.reference, ".text.embed")
        self.assertEqual(text[:16], ref[:16])
        self.assertEqual(text[32:48], ref[0x70:0x80])
        self.assertEqual(text[64:96], self.pack[:32])
        for i in range(4):
            pc = 0x60+i*32
            low, high = struct.unpack_from("<QQ", text, pc)
            self.assertEqual((low >> 40)*4, 0x380+8*i)
            self.assertEqual(low >> 16 & 255, 2+2*i)
            self.assertEqual(high & 0xffff, 0xa00)
            self.assertEqual(text[pc+30] >> 4 | (text[pc+31] << 4), 32)
        expected = bytearray(self.pack[0x120:0x240])
        for offset in (0x124, 0x1b4, 0x1c4, 0x218):
            self.assertEqual(expected[offset-0x120], 255)
            expected[offset-0x120] = 4
        self.assertEqual(text[0xe0:0x200], expected)
        self.assertEqual(text[0x200:], self.pack[-16:]*8)

    def test_bridge(self):
        text = read((HERE / "bridge.cubin").read_bytes(), ".text.embed")
        expected = bytearray(read(self.template, ".text.embed"))
        math = bytearray(self.pack[0x1e0:0x210])
        math[4], math[20] = 0, 4
        math[14] = (math[14] & 15) | 0xc0
        expected[0x190:0x1c0] = math
        expected[0x1c4] = 10
        self.assertEqual(text, expected)


if __name__ == "__main__":
    unittest.main()
