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

        int[] d = { 4, 5 }; 
        var tensor = Tensor.Create(d, Location.Device, ZeroInit.Zero).Item;
        Tensor.NormInit(tensor);
        var data = Tensor.Get(tensor).Item;

        float[] values = new float[20];
        Marshal.Copy(data, values, 0, values.Length);
        
        Console.WriteLine(string.Join(", ", values));
    }
}
