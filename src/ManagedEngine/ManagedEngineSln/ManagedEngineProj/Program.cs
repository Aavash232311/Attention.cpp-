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
        var tensor1 = Tensor.Ones([2, 2, 2], location:Location.Device,  dataType:DataType.Int64);
        var tensor2 = Tensor.Normal([2, 2, 2], stdDev:0.9f, center:0.0f, dataType:DataType.Float32, location:Location.Device);
        
        
        // Console.WriteLine(tensor);
        // Console.WriteLine(tensor1);
        // Console.WriteLine(tensor2);
        
        Array arr = new double[,,]
        {
            { { 1, 2, 3 }, { 4, 5, 6 } },
            { { 7, 8, 9 }, { 10, 11, 12 } }
        };

        var query = Tensor.Init(arr);
        Console.WriteLine(query);
        Console.WriteLine(query.DataTypes);
    }
}