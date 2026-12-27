using System.Runtime.InteropServices;
using System.Text;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
internal static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        if (args is ["--worker", var stage] && stage is ("reference" or "embed" or "bridge"))
        {
            // A native driver failure can terminate this process. Flush each step first.
            using var output = new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true };
            try
            {
                Driver.Check(stage, output.WriteLine);
                output.WriteLine(CheckRunner.Success);
                return 0;
            }
            catch (Exception ex)
            {
                output.WriteLine(ex is DllNotFoundException
                    ? "Windows could not load the NVIDIA graphics driver." : ex.Message);
                return 1;
            }
        }
        using var cancel = new CancellationTokenSource();
        ApplicationConfiguration.Initialize();
        var window = new Form {
            Text = "llm.asm  /  Blackwell", ClientSize = new Size(760, 620),
            MinimumSize = new Size(610, 410), Padding = new Padding(24),
            BackColor = Color.FromArgb(18, 25, 35), ForeColor = Color.White,
            Font = new Font("Segoe UI", 11)
        };
        var title = new Label { Dock = DockStyle.Top, Height = 54,
            Font = new Font("Segoe UI Semibold", 20), Text = "Checking your graphics card" };
        var description = new Label { Dock = DockStyle.Top, Height = 70,
            Text = "This checks one part of llm.asm on your graphics card.\nIt runs on this computer. Nothing is sent online." };
        var log = new TextBox { Dock = DockStyle.Fill, Multiline = true, ReadOnly = true,
            BorderStyle = BorderStyle.None, BackColor = window.BackColor, ForeColor = Color.LightCyan,
            Font = new Font("Consolas", 10), ScrollBars = ScrollBars.Vertical };
        var copy = new Button { Dock = DockStyle.Bottom, Height = 48, Text = "Please wait…",
            Enabled = false, FlatStyle = FlatStyle.Flat, BackColor = Color.MediumAquamarine,
            ForeColor = Color.Black };
        window.Controls.AddRange([log, copy, description, title]);
        copy.Click += (_, _) => {
            try
            {
                Clipboard.SetText(title.Text + Environment.NewLine + log.Text);
                copy.Text = "Copied! Paste the result into your chat";
            }
            catch (ExternalException) { copy.Text = "Clipboard busy. Click to try again"; }
        };
        window.FormClosed += (_, _) => cancel.Cancel();
        window.Shown += async (_, _) => {
            string result = Path.Combine(Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData), "Sm120Check", "Result.txt");
            void Record(string line)
            {
                if (!log.IsDisposed) log.AppendText(line + Environment.NewLine);
                try { File.AppendAllText(result, line + Environment.NewLine); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(result)!);
                File.WriteAllText(result, "");
                Record("llm.asm GPU check v5  /  Windows " + Environment.OSVersion.Version);
                async Task<bool> Check(string stage, string label)
                {
                    Record(label);
                    var start = new System.Diagnostics.ProcessStartInfo(Environment.ProcessPath!);
                    start.ArgumentList.Add("--worker");
                    start.ArgumentList.Add(stage);
                    try
                    {
                        await CheckRunner.Run(start, Record, cancel.Token);
                        return true;
                    }
                    catch (Exception error) when (!cancel.IsCancellationRequested)
                    {
                        Record(error.Message);
                        return false;
                    }
                }
                // CUDA 700/715 poisons the current process. Each check owns
                // its context and exits before the next process starts.
                bool reference = await Check("reference", "1 / NVIDIA embedding reference");
                bool native = reference && await Check("embed", "2 / llm.asm with Windows pointer loads");
                bool bridge = reference && !native && await Check("bridge", "3 / llm.asm with NVIDIA addressing");
                if (window.IsDisposed) return;
                title.Text = native ? "Embedding check passed" :
                    bridge ? "Compatibility mode passed" : "The check didn’t pass";
                description.Text = native || bridge
                    ? "All test values matched for the selected path. This tests one calculation, not full chat."
                    : "The check stopped automatically. Copy the report below.";
                Record(title.Text);
            }
            catch (Exception ex)
            {
                if (window.IsDisposed) return;
                title.Text = "The check didn’t pass";
                description.Text = "This doesn’t mean your laptop is broken.\nCopy the result below so we can see what happened.";
                Record(ex.Message);
            }
            if (window.IsDisposed) return;
            copy.Text = "Copy result";
            copy.Enabled = true;
        };
        Application.Run(window);
        return 0;
    }
}

internal static class Driver
{
    const string Lib = "nvcuda.dll";
    [DllImport(Lib)] static extern int cuInit(uint flags);
    [DllImport(Lib)] static extern int cuDeviceGetCount(out int count);
    [DllImport(Lib)] static extern int cuDeviceGet(out int device, int ordinal);
    [DllImport(Lib)] static extern int cuDeviceGetName(StringBuilder name, int length, int device);
    [DllImport(Lib)] static extern int cuDeviceTotalMem_v2(out nuint bytes, int device);
    [DllImport(Lib)] static extern int cuDeviceGetAttribute(out int value, int attribute, int device);
    [DllImport(Lib)] static extern int cuDevicePrimaryCtxRetain(out nint ctx, int device);
    [DllImport(Lib)] static extern int cuDevicePrimaryCtxRelease_v2(int device);
    [DllImport(Lib)] static extern int cuCtxSetCurrent(nint ctx);
    [DllImport(Lib)] static extern int cuModuleLoadData(out nint module, nint image);
    [DllImport(Lib)] static extern int cuModuleGetFunction(out nint function, nint module, string name);
    [DllImport(Lib)] static extern int cuModuleUnload(nint module);
    [DllImport(Lib)] static extern int cuMemAlloc_v2(out ulong ptr, nuint size);
    [DllImport(Lib)] static extern int cuMemFree_v2(ulong ptr);
    [DllImport(Lib)] static extern int cuMemcpyHtoD_v2(ulong dest, byte[] src, nuint size);
    [DllImport(Lib)] static extern int cuMemcpyDtoH_v2([Out] float[] dest, ulong src, nuint size);
    [DllImport(Lib)] static extern int cuLaunchKernel(nint fn, uint gx, uint gy, uint gz,
        uint bx, uint by, uint bz, uint shared, nint stream, nint[] args, nint extra);
    [DllImport(Lib)] static extern int cuGetErrorName(int error, out nint name);

    static void Ok(int rc, [System.Runtime.CompilerServices.CallerArgumentExpression("rc")] string call = "")
    {
        if (rc == 0) return;
        cuGetErrorName(rc, out var name);
        string error = $"{call.Split('(')[0]} returned {rc} {Marshal.PtrToStringAnsi(name)}";
        throw new Exception(error);
    }

    [DllImport(Lib)] static extern int cuDriverGetVersion(out int version);
    [DllImport(Lib)] static extern int cuCtxSynchronize();

    public static void Check(string stage, Action<string> report)
    {

        Ok(cuInit(0));
        Ok(cuDriverGetVersion(out int version));

        Ok(cuDeviceGetCount(out int count));
        for (int i = 0; i < count; i++)
        {
            Ok(cuDeviceGet(out int device, i));
            Ok(cuDeviceGetAttribute(out int major, 75, device));
            Ok(cuDeviceGetAttribute(out int minor, 76, device));
            var name = new StringBuilder(256);
            Ok(cuDeviceGetName(name, name.Capacity, device));
            Ok(cuDeviceTotalMem_v2(out var bytes, device));
            if (stage == "reference") report($"{name}  {bytes >> 20} MiB  SM {major}.{minor}  API {version}");
            if (major != 12 || minor != 0) continue;

            Ok(cuDevicePrimaryCtxRetain(out var ctx, device));
            try
            {
                Ok(cuCtxSetCurrent(ctx));
                TestModule(stage, report);
            }
            finally { cuCtxSetCurrent(0); cuDevicePrimaryCtxRelease_v2(device); }
            return;
        }
        throw new Exception("No SM 12.0 device found. Check the NVIDIA driver and GPU mode.");
    }

    static void TestModule(string stage, Action<string> report)
    {
        string file = stage + ".cubin";
        using var resource = typeof(Driver).Assembly.GetManifestResourceStream(file)
            ?? throw new InvalidDataException($"Missing {file}");
        byte[] image = new byte[resource.Length];
        resource.ReadExactly(image);
        // Keep a stable, aligned native address for the full module lifetime.
        var ptr = Marshal.AllocHGlobal(image.Length);
        try
        {
            Marshal.Copy(image, 0, ptr, image.Length);
            report("Loading kernel");
            Ok(cuModuleLoadData(out var module, ptr));
            bool completed = false;
            try
            {
                Ok(cuModuleGetFunction(out var fn, module, "embed"));
                Run(fn, 512, 1, 0, report);
                Run(fn, 1536, 2, 32, report);
                completed = true;
            }
            finally
            {
                // CUDA can repeat an earlier asynchronous failure at unload.
                // Keep the original exception and its call site in that case.
                int rc = cuModuleUnload(module);
                if (completed) Ok(rc, "cuModuleUnload");
            }
        }
        finally { Marshal.FreeHGlobal(ptr); }

    }

    static void Run(nint fn, int dim, int row, int padding, Action<string> report)
    {
        int stride = dim + dim / 16 + padding, state = (row + 1) * stride, output = state + 16;
        byte[] data = new byte[output + dim * 4 + 64];
        data[state] = (byte)row;
        for (int i = 0; i < dim; i++) data[row * stride + i] = (byte)(i + 17 * row);
        for (int b = 0; b < dim / 32; b++)
            BitConverter.TryWriteBytes(data.AsSpan(row * stride + dim + 2*b), (Half)((b+1) / 16f));
        Array.Fill(data, (byte)0xa5, output, dim * 4);
        Ok(cuMemAlloc_v2(out ulong ptr, (nuint)data.Length));
        try
        {
            Ok(cuMemcpyHtoD_v2(ptr, data, (nuint)data.Length));
            // One 32-byte, 8-aligned parameter block matches the engine's cbuf layout.
            ulong[] args = [ptr, ptr + (ulong)output, ptr + (ulong)state, ((ulong)stride << 32) | (uint)dim];
            var pin = GCHandle.Alloc(args, GCHandleType.Pinned);
            try { Ok(cuLaunchKernel(fn, (uint)dim / 256, 1, 1, 256, 1, 1, 0, 0, [pin.AddrOfPinnedObject()], 0)); }
            finally { pin.Free(); }
            report($"Checking {dim} values");
            Ok(cuCtxSynchronize());
            float[] values = new float[dim + 16];
            Ok(cuMemcpyDtoH_v2(values, ptr + (ulong)output, (nuint)values.Length * 4));
            for (int i = 0; i < values.Length; i++)
            {
                float expected = i >= dim ? 0 : (sbyte)(i + 17 * row) * ((i / 32 + 1) / 16f);
                if (values[i] != expected)
                    throw new Exception($"Element {i} expected {expected}, got {values[i]}.");
            }
        }
        finally { cuMemFree_v2(ptr); }
    }
}
