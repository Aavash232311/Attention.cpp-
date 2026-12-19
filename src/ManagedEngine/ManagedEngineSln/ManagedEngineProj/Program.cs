using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var tensor = new Tensor([2, 2, 6, 3], Location.Device, ZeroInit.Zero, DataType.Float32);
        tensor.NormInit();
        
        Console.WriteLine(tensor);
        Console.WriteLine(tensor.Shape);
        
        Console.WriteLine(tensor[1, 2]);
    }
}
