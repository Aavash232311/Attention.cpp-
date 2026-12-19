using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var tensor = Tensor.Zeros([2, 2, 3]);
        var tensor1 = Tensor.Ones([2, 2, 2], location:Location.Device);
   
        Console.WriteLine(tensor1);
    }
}