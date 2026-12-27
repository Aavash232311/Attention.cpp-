using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{                                 
    public static void Main(String[] args)
    {
        var t = Tensor.Init(new float[] { 2, 3, 4 }, location: Location.Device);
        Console.WriteLine(t * 4.0f);
    }
}
