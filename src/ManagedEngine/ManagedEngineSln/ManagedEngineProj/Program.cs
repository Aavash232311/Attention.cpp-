using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{                                 
    public static void Main(String[] args)
    {
        using var tensorScope = new TensorScope();
        var tensor1 = Tensor.Ones([2, 2, 2], location: Location.Device, dataType: DataType.Int32);

        var summedTensor = tensor1 + 20;
        Console.WriteLine(summedTensor);
        
        
    }
}
