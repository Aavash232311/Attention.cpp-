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

        using var tensor1 = Tensor.Ones([1, 2, 3], location: Location.Device);
        using var tensor2 = Tensor.Ones([1, 2, 3], location: Location.Device);
        using var tensor3 = Tensor.Ones([1, 2, 3], location: Location.Device);
        
        Console.WriteLine(tensor1 + tensor2 + tensor3);

    }
}
