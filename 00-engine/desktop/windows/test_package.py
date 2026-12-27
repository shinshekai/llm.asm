"""Compare the embedded SM120 text byte for byte with the dense pack."""
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from package_kernel import DENSE, HERE


class KernelImage(unittest.TestCase):
    def test_preserved_container(self):
        # v2 truncated the ELF section count and cleared the alternate IR.
        # Only native code, register count and exit offsets may change.
        control = bytearray((HERE / "control.cubin").read_bytes())
        actual = (HERE / "embed.cubin").read_bytes()
        base, = struct.unpack_from("<Q", control, 40)
        size, count, strings = struct.unpack_from("<HHH", control, 58)
        self.assertEqual(count, 22)
        headers = [struct.unpack_from("<IIQQQQ", control, base+i*size) for i in range(count)]
        table = headers[strings][4]
        sections = {control[table+h[0]:].split(b"\0", 1)[0].decode(): h[4:] for h in headers}
        self.assertIn(".nv.capmerc.text.embed", sections)
        text, length = sections[".text.embed"]
        control[text:text+length] = actual[text:text+length]
        info, _ = sections[".nv.info"]
        struct.pack_into("<I", control, info+8, 24)
        func, length = sections[".nv.info.embed"]
        exits = control.index(bytes.fromhex("041c0800"), func, func+length)
        struct.pack_into("<II", control, exits+4, 0x170, 0x240)
        self.assertEqual(actual, bytes(control))

    def test_relocation(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "kernel"
            subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata",
                            DENSE / "build/kernels_sm86.o", raw], check=True)
            expected = bytearray(raw.read_bytes()[:768])
        # Check the executable PT_LOAD segment independently of the section table.
        image = (HERE / "embed.cubin").read_bytes()
        phoff, = struct.unpack_from("<Q", image, 32)
        size, count = struct.unpack_from("<HH", image, 54)
        segments = [struct.unpack_from("<IIQQQQ", image, phoff+i*size) for i in range(count)]
        start, length = [(s[2], s[5]) for s in segments if s[:2] == (1, 5)][0]
        actual = image[start:start+length]
        for i in range(8):
            index = (2 + 2*i)*16 + 5
            self.assertEqual(expected[index:index+2], (0x58+i).to_bytes(2, "little"))
            expected[index:index+2] = (0xe0+i).to_bytes(2, "little")
        # Three global loads and one store use the driver's UR4 descriptor.
        for offset in (0x124, 0x1b4, 0x1c4, 0x218):
            self.assertEqual(expected[offset], 255)
            expected[offset] = 4
        prefix = struct.pack("<QQQQ", 0x00006b00ff0477ac, 0x000e680008000a00,
                             0x7918, 0x002fe80000000000)
        self.assertEqual(actual, prefix + expected + expected[-16:]*14)

    def test_probe_boundaries(self):
        image = (HERE / "embed.cubin").read_bytes()
        base, = struct.unpack_from("<Q", image, 40)
        text, = struct.unpack_from("<Q", image, base + 12*64 + 24)
        body = text + 32
        for stage, mask in (("state", 4), ("weights", 3)):
            probe = (HERE / (stage + ".cubin")).read_bytes()
            # Only the removed arithmetic and its scoreboard waits differ.
            expected = bytearray(image)
            nop = expected[body+0x2f0:body+0x300]
            expected[body+0x1e0:body+0x210] = nop * 3
            if stage == "state":
                expected[body+0x160:body+0x1d0] = nop * 7
            pc = body + (0x160 if stage == "state" else 0x1e0)
            struct.pack_into("<QQ", expected, pc, 0x7918, 0xfe80000000000 | mask << 52)
            self.assertEqual(probe, expected)


if __name__ == "__main__":
    unittest.main()
