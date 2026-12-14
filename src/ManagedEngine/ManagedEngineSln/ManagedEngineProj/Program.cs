using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Middleware;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var linear = LinearNative.Linear_Create(
            128, 256, 64, 16, 8, 0, 1
        );

        int[] d = { 4, 5, 6 };
        var tensor = new Tensor(d, Location.Host, ZeroInit.Zero);
        tensor.NormInit();
        
        Console.WriteLine(tensor);
    }
}
