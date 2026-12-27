using System.Diagnostics;

internal static class CheckRunner
{
    public const string Success = "PASS   k_embed_dequant   512/512 values match exactly.";

    public static async Task Run(ProcessStartInfo start, Action<string> log,
        CancellationToken cancel, int timeoutMs = 60000)
    {
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        start.RedirectStandardOutput = true;
        using var worker = Process.Start(start) ?? throw new Exception("Could not start GPU check.");
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        limit.CancelAfter(timeoutMs);
        string? last = null;
        try
        {
            while (await worker.StandardOutput.ReadLineAsync(limit.Token) is string line)
            {
                last = line;
                log(line);
            }
            await worker.WaitForExitAsync(limit.Token);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            throw new TimeoutException("The GPU check stopped responding.");
        }
        finally
        {
            if (!worker.HasExited) worker.Kill();
        }
        if (worker.ExitCode != 0 || last != Success)
            throw new Exception($"The GPU check stopped. Exit code 0x{worker.ExitCode:X8}.");
    }
}
