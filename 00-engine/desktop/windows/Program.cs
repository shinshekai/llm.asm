using System.Runtime.InteropServices;
using System.Text;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
internal static class Program
{
    [STAThread]
    static void Main()
    {
        ApplicationConfiguration.Initialize();
        var window = new Form {
            Text = "llm.asm  /  Blackwell", ClientSize = new Size(710, 430),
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
        window.Shown += async (_, _) => {
            log.Text = "Looking for your NVIDIA graphics card…\r\n";
            IProgress<string> progress = new Progress<string>(s => {
                if (!log.IsDisposed) log.AppendText(s + "\r\n");
            });
            try
            {
                await Task.Run(() => Driver.Check(progress));
                if (window.IsDisposed) return;
                title.Text = "Your graphics card passed";
                description.Text = "All 512 answers matched. This confirms one calculation works.\nRunning a full language model still needs more development.";
            }
            catch (Exception ex)
            {
                if (window.IsDisposed) return;
                title.Text = "The check didn’t pass";
                description.Text = "This doesn’t mean your laptop is broken.\nCopy the result below so we can see what happened.";
                log.AppendText(ex is DllNotFoundException
                    ? "Windows could not load the NVIDIA graphics driver."
                    : ex.Message);
            }
            if (window.IsDisposed) return;
            copy.Text = "Copy result";
            copy.Enabled = true;
        };
        Application.Run(window);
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
    [DllImport(Lib)] static extern int cuModuleLoadData(out nint module, byte[] image);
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
        throw new Exception($"{call.Split('(')[0]} returned {rc} {Marshal.PtrToStringAnsi(name)}");
    }

    public static void Check(IProgress<string> report)
    {
        Ok(cuInit(0));
        Ok(cuDeviceGetCount(out int count));
        for (int i = 0; i < count; i++)
        {
            Ok(cuDeviceGet(out int device, i));
            Ok(cuDeviceGetAttribute(out int major, 75, device));
            Ok(cuDeviceGetAttribute(out int minor, 76, device));
            var name = new StringBuilder(256);
            Ok(cuDeviceGetName(name, name.Capacity, device));
            Ok(cuDeviceTotalMem_v2(out var bytes, device));
            report.Report($"{name}   {bytes >> 20} MiB   SM {major}.{minor}");
            if (major != 12 || minor != 0) continue;
            Ok(cuDevicePrimaryCtxRetain(out var ctx, device));
            try
            {
                Ok(cuCtxSetCurrent(ctx));
                using var resource = typeof(Driver).Assembly.GetManifestResourceStream("embed.cubin")!;
                byte[] image = new byte[resource.Length];
                resource.ReadExactly(image);
                Ok(cuModuleLoadData(out var module, image));
                try
                {
                    Ok(cuModuleGetFunction(out var fn, module, "embed"));
                    Run(fn);
                    report.Report("PASS   k_embed_dequant   512/512 values match exactly.");
                }
                finally { cuModuleUnload(module); }
            }
            finally { cuCtxSetCurrent(0); cuDevicePrimaryCtxRelease_v2(device); }
            return;
        }
        throw new Exception("No SM 12.0 device found. Check the NVIDIA driver and GPU mode.");
    }

    static void Run(nint fn)
    {
        const int dim = 512, stride = dim + dim / 16, state = 2 * stride, output = state + 16;
        byte[] data = new byte[output + dim * 4];
        data[state] = 1; // select the second packed row
        for (int i = 0; i < dim; i++) data[stride + i] = (byte)i;
        for (int b = 0; b < dim / 32; b++)
            BitConverter.TryWriteBytes(data.AsSpan(stride + dim + 2*b), (Half)((b+1) / 16f));
        Ok(cuMemAlloc_v2(out ulong ptr, (nuint)data.Length));
        try
        {
            Ok(cuMemcpyHtoD_v2(ptr, data, (nuint)data.Length));
            // One 32-byte, 8-aligned parameter block matches the engine's cbuf layout.
            ulong[] args = [ptr, ptr + output, ptr + state, ((ulong)stride << 32) | dim];
            var pin = GCHandle.Alloc(args, GCHandleType.Pinned);
            try { Ok(cuLaunchKernel(fn, dim / 256, 1, 1, 256, 1, 1, 0, 0, [pin.AddrOfPinnedObject()], 0)); }
            finally { pin.Free(); }
            float[] values = new float[dim];
            Ok(cuMemcpyDtoH_v2(values, ptr + output, dim * 4));
            for (int i = 0; i < dim; i++)
            {
                float expected = (sbyte)i * ((i / 32 + 1) / 16f);
                if (values[i] != expected)
                    throw new Exception($"Element {i} expected {expected}, got {values[i]}.");
            }
        }
        finally { cuMemFree_v2(ptr); }
    }
}
