"""Run with python3 desktop/test_chat.py under X11 or xvfb-run."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import chat


class WindowTest(unittest.TestCase):
    def wait(self, condition):
        deadline = time.monotonic() + 4
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            self.root.update()
            time.sleep(.01)

    def test_session(self):
        self.root = chat.tk.Tk()
        app = chat.Chat(self.root)
        self.addCleanup(app.close)
        with tempfile.TemporaryDirectory() as folder:
            engine = Path(folder) / "fake"
            engine.write_text(r'''#!/usr/bin/env python3
import os, sys, time
assert "--chat" in sys.argv and "a model.gguf" in sys.argv
os.write(2, b"\n> ")
for line in sys.stdin:
    if line == "fail\n":
        sys.exit("model error")
    if line != "/clear\n":
        os.write(1, line.encode() + b"\xe2")
        time.sleep(.05)
        os.write(1, b"\x9c\x93")
    os.write(2, b"\n> ")
''')
            engine.chmod(0o700)
            with patch.object(chat, "ENGINE", engine), patch.object(
                    chat.filedialog, "askopenfilename", return_value="a model.gguf"):
                app.open()
                self.wait(lambda: app.ready)
                for text in ("first", "second"):
                    app.entry.insert(0, text)
                    app.submit.invoke()
                    self.assertFalse(app.ready)
                    self.wait(lambda: app.ready)
                self.assertEqual(app.log.get("1.0", "end").count("✓"), 2)
                app.reset.invoke()
                self.wait(lambda: app.ready)
                self.assertFalse(app.log.get("1.0", "end").strip())
                app.entry.insert(0, "fail")
                app.send()
                self.wait(lambda: app.proc is None)
                self.assertIn("model error", app.log.get("1.0", "end"))
                app.open()
                self.wait(lambda: app.ready)
                proc = app.proc
                app.stop()
                self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
