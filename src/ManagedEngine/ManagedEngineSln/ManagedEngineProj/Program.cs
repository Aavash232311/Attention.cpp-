using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var tensor1 = Tensor.Normal([2, 2, 2], stdDev:0.9f, center:0.0f, dataType:DataType.Float32, location:Location.Device);
        var tensor2 = Tensor.Normal([2, 2, 2], stdDev: 0.9f, center: 0.0f, dataType: DataType.Float32, location: Location.Device);
        
        Console.WriteLine(tensor1 + "  " + tensor1.Shape);
        Console.WriteLine(tensor2 + " " + tensor2.Shape);
        Console.WriteLine(Tensor.IsBroadcastable(tensor1, tensor2));
        
        TensorNative.Dynamic_Tensor_Addition(tensor1.Handle, tensor2.Handle, DataType.Float32);
    }
}