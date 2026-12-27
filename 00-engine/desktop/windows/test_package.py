"""Compare the embedded SM120 text byte for byte with the dense pack."""
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from package_kernel import DENSE, HERE


class KernelImage(unittest.TestCase):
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
        self.assertEqual(actual, expected + expected[-16:]*16)


if __name__ == "__main__":
    unittest.main()
