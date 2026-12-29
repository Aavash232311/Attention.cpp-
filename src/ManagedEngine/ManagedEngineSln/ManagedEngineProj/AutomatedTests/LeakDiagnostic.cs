using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using ManagedEngineProj.Core;
using ManagedEngineProj.Core.Tensor;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;


// Not written by me. Automated test to help me inspect GPU data leak.

public static class LeakDiagnostic
{
    public static void Main(string[] args) => Run(args);
    // 256*256*64 floats = 16 MiB per tensor, large enough to see in nvidia-smi
    private static readonly int[] Shape = { 256, 256, 64 };

    // args: diag <none|scope|using> <csvPath> <iterations>
    public static void Run(string[] args)
    {
        string mode = args[1];
        int iterations = int.Parse(args[3]);

        using var csv = new StreamWriter(args[2]) { AutoFlush = true };
        csv.WriteLine("iteration,phase,vram_mib,rss_mib,gc_count");

        using var a = NewOnes();
        using var b = NewOnes();
        using var c = NewOnes();
        Sample(csv, 0, "baseline");

        for (int i = 1; i <= iterations; i++)
        {
            Step(mode, a, b, c);
            if (i % 5 == 0 || i == iterations) Sample(csv, i, "loop");
        }

        // Force the backup path: anything still allocated after this is held or leaked
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        
        Sample(csv, iterations, "after_gc");
        Console.WriteLine($"released={TensorHandle.Released}");
    }

    private static Tensor NewOnes() =>
        Tensor.Ones((int[])Shape.Clone(), location: Location.Device, dataType: DataType.Float32);

    // NoInlining so temporaries really become unreachable when this returns
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Step(string mode, Tensor a, Tensor b, Tensor c)
    {
        if (mode == "scope")
        {
            using var scope = new TensorScope();
            var r = a + b + c;
        }
        else if (mode == "using")
        {
            using var t = a + b;
            using var r = t + c;
        }
        else
        {
            var r = a + b + c;   // nobody disposes these
        }
    }

    private static void Sample(StreamWriter csv, int iteration, string phase)
    {
        using var self = Process.GetCurrentProcess();
        double rss = self.WorkingSet64 / 1048576.0;
        csv.WriteLine(string.Format(CultureInfo.InvariantCulture, "{0},{1},{2},{3:F1},{4}",
            iteration, phase, VramMib(), rss, GC.CollectionCount(0)));
    }

    private static int VramMib()
    {
        var info = new ProcessStartInfo("nvidia-smi",
            "--query-compute-apps=pid,used_memory --format=csv,noheader,nounits")
        { RedirectStandardOutput = true };

        using var p = Process.Start(info)!;
        string output = p.StandardOutput.ReadToEnd();
        p.WaitForExit();

        foreach (var line in output.Split('\n'))
        {
            var parts = line.Split(',');
            if (parts.Length == 2 && int.TryParse(parts[0], out int pid) && pid == Environment.ProcessId
                && int.TryParse(parts[1], out int mib))
                return mib;
        }
        return -1;
    }
}