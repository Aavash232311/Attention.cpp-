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

        using var linear = new LinearModule(3, 3);
        Console.WriteLine("Weight");
        Console.WriteLine(linear.Weight());
        Console.WriteLine("Bias");
        Console.WriteLine(linear.Bias());
        Console.WriteLine("tensor");
        Console.WriteLine(tensor1);
        Console.WriteLine("Weighted sum");
        Console.WriteLine(linear.Forward(tensor1));
    }
}