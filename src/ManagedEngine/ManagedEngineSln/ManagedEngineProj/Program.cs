using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        var linear = LinearNative.Linear_Create(
            128, 256, 64, 16, 8, 0, 1
        );

        int[] d = { 4, 5 };
        var tensor = TensorNative.Tensor_Create(d, d.Length, 0, 1);
        TensorNative.Tensor_NormalInit(tensor);
        var data = TensorNative.Tensor_Get(tensor);
        float[] values = new float[20];
        Marshal.Copy(data, values, 0, values.Length);

        Console.WriteLine(string.Join(", ", values));
    }
}
