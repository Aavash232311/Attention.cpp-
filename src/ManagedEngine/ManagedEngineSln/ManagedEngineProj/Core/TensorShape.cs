using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Core;

public partial class Tensor
{

    protected virtual void PrintTensorScreen()
    {
        var totalElements = ShapeVector.Aggregate(1, (a, b) => a * b);

        Array tempBuffer = DataTypes switch
        {
            DataType.Float32 => new float[totalElements],
            DataType.Float64 => new double[totalElements],
            DataType.Int32 => new int[totalElements],
            DataType.Int64 => new long[totalElements],
            _ => throw new NotSupportedException()
        };

        var data = TensorNative.Tensor_Get(Handle, DataTypes);
        if (data == IntPtr.Zero)
            throw new InvalidOperationException($"Native tensor copy failed for {DataTypes}.");

        try
        {
            switch (DataTypes)
            {
                case DataType.Float32:
                    Marshal.Copy(data, (float[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Float64:
                    Marshal.Copy(data, (double[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Int32:
                    Marshal.Copy(data, (int[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Int64:
                    Marshal.Copy(data, (long[])tempBuffer, 0, totalElements);
                    break;
            }
        }
        finally
        {
            TensorNative.Tensor_Free(data);
        }
        _services.UnfoldTensor(ShapeVector, tempBuffer, Format, Site);
    }

}
