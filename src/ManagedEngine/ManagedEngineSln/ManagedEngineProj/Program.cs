using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        using var tensor1 = Tensor.Normal([2, 2, 2], stdDev:0.9f, center:0.0f, dataType:DataType.Float32, location:Location.Device);
        using var tensor2 = Tensor.Normal([2, 2, 2], stdDev: 0.9f, center: 0.0f, dataType: DataType.Float32, location: Location.Device);
        
        Console.WriteLine(tensor1 + "  " + tensor1.Shape);
        Console.WriteLine(tensor2 + " " + tensor2.Shape);
        // Console.WriteLine(Tensor.IsBroadcastable(tensor1, tensor2));
        
        // if the user forgets "using" then there is a memory leak, but we need to figure that out.
        using var tensorAdd = Tensor.TensorAddition(tensor1, tensor2);
        Console.WriteLine(tensorAdd);
    }
}
