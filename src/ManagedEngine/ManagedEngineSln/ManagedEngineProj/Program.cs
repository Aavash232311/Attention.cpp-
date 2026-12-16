using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Middleware;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var tensor = new Tensor<float>([2, 2, 6], Location.Device, ZeroInit.Zero);
        tensor.NormInit();
        Console.WriteLine(tensor);
    }
}
