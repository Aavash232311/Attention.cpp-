using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core.Linear;
using ManagedEngineProj.Core.Tensor;

namespace ManagedEngineProj;

public static class Program
{                                 
    public static void Main(String[] args)
    {
        using var tensorScope = new TensorScope();

        using var tensor1 = Tensor.Ones([1, 2, 3], location: Location.Device);
        using var tensor2 = Tensor.Ones([1, 2, 3], location: Location.Device);
        using var tensor3 = Tensor.Ones([1, 2, 3], location: Location.Device);

        using var linear = LinearModule.Linear(2, 2);
        
        Console.WriteLine(tensor1);
        Console.WriteLine(linear);
    }
}