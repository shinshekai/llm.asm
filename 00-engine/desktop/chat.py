"""Local Linux desktop for the dense engine's line-oriented --chat mode."""
import codecs
import os
from pathlib import Path
import subprocess
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

ENGINE = Path(__file__).resolve().parents[1] / "bin" / "asm-llm-gpu"


class Chat:
    def __init__(self, root):
        self.root = root
        self.proc = None
        root.title("llm.asm   /   Local chat")
        root.geometry("850x640")
        root.minsize(620, 400)
        root.protocol("WM_DELETE_WINDOW", self.close)
        bar = ttk.Frame(root, padding=14)
        bar.pack(fill="x")
        ttk.Label(bar, text="llm.asm", font=("Sans", 17, "bold")).pack(side="left")
        ttk.Button(bar, text="Open GGUF…", command=self.open).pack(side="right")
        self.reset = ttk.Button(bar, text="New chat", command=lambda: self.send(True))
        self.reset.pack(side="right", padx=8)
        ttk.Button(bar, text="Unload", command=self.stop).pack(side="right")
        self.model = ttk.Label(root, text="Dense Qwen3   /   GPU 0", padding=(18, 0, 18, 10))
        self.model.pack(fill="x")
        self.status = ttk.Label(root, padding=12)
        self.status.pack(side="bottom", fill="x")
        row = ttk.Frame(root, padding=(16, 12, 16, 0))
        row.pack(side="bottom", fill="x")
        self.entry = ttk.Entry(row, font=("Sans", 12))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda event: self.send())
        self.submit = ttk.Button(row, text="Send", command=self.send)
        self.submit.pack(side="right", padx=(10, 0), ipady=3)
        self.log = ScrolledText(root, wrap="word", bg="#151c26", fg="#edf2f8",
                                padx=22, pady=18, font=("Sans", 12), state="disabled")
        self.log.pack(fill="both", expand=True, padx=16)
        self.log.tag_configure("role", foreground="#68dfc1", font=("Sans", 10, "bold"))
        self.state("Open a dense Qwen3 Q8_0 or Q4_K_M model to begin.")
        root.after(30, self.poll)

    def state(self, text, ready=False):
        self.status.configure(text=text)
        self.ready = ready
        for widget in (self.submit, self.reset, self.entry):
            widget.configure(state="normal" if ready else "disabled")
        if ready:
            self.entry.focus_set()

    def append(self, text, tag=""):
        self.log.configure(state="normal")
        if text is None:
            self.log.delete("1.0", "end")
        else:
            self.log.insert("end", text, tag)
            self.log.see("end")
        self.log.configure(state="disabled")

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("GGUF model", "*.gguf")])
        if not path:
            return
        self.stop()
        self.append(None)
        self.model.configure(text=Path(path).name)
        self.errors = b""
        self.decoder = codecs.getincrementaldecoder("utf8")("replace")
        try:
            self.proc = subprocess.Popen(
                [ENGINE, "-m", path, "--gpu", "0", "--chat", "--kv-fp16",
                 "--max-seq", "8192", "-n", "512"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0)
            for pipe in (self.proc.stdout, self.proc.stderr):
                os.set_blocking(pipe.fileno(), False)
        except OSError as error:
            self.stop()
            self.state(str(error))
            return
        self.state("Loading model on GPU 0…")

    def send(self, clear=False):
        if not self.ready:
            return
        text = "/clear" if clear else self.entry.get().strip()
        if not text:
            return
        data = (text + "\n").encode()
        if not clear and (text in {"/quit", "/exit", "/clear", "/stats"} or
                          any(c in text for c in "\r\n\0") or len(data) > 4096):
            self.state("Use one line under 4096 bytes. Engine commands are reserved.", True)
            return
        try:
            self.proc.stdin.write(data)
        except BrokenPipeError:
            return
        self.entry.delete(0, "end")
        if clear:
            self.append(None)
        else:
            self.append("YOU\n", "role")
            self.append(text + "\n\n")
            self.append("ASSISTANT\n", "role")
        self.state("Clearing…" if clear else "Generating…")

    def poll(self):
        self.root.after(30, self.poll)
        if not self.proc:
            return
        code = self.proc.poll()
        # The engine writes the next prompt on stderr after all token bytes.
        # Drain stdout second so the last token stays with its turn.
        while chunk := self.proc.stderr.read(65536):
            self.errors = (self.errors + chunk)[-4096:]
        while chunk := self.proc.stdout.read(65536):
            self.append(self.decoder.decode(chunk))
        if code is not None:
            self.stop()
            self.append(self.decoder.decode(b"", final=True))
            self.append("\n" + self.errors.decode(errors="replace"))
            self.state(f"Engine exited ({code}). Check model, NVIDIA driver and VRAM.")
        elif self.errors.endswith(b"\n> "):
            full = b"Context limit reached" in self.errors
            if self.log.compare("end-1c", ">", "1.0"):
                self.append("\n\n")
            self.errors = b""
            self.state("Context full. Choose New chat." if full else "Ready", True)

    def stop(self):
        if self.proc:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                pipe.close()
            self.proc = None
        self.model.configure(text="Dense Qwen3   /   GPU 0")
        self.state("No model loaded")

    def close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Chat(window)
    window.mainloop()
