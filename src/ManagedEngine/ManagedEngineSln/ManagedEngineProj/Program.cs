using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Middleware;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var tensor = new Tensor([2, 2, 6], Location.Host, ZeroInit.Zero, DataType.Float32);
        tensor.NormInit();
        Console.WriteLine(tensor);
    }
}
