using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Core;

public partial class Tensor
{
    /// <summary>
    /// Our C# framework here manages tensor operations while leaving heavy part on C++ side.
    /// This fetches flat cont array based on the tensor specified datatypes on a temp buffer.
    /// </summary>
    protected virtual Array GetTempBuffer()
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
        
        return tempBuffer;
    }
    protected virtual void PrintTensorScreen()
    {
        _services.UnfoldTensor(ShapeVector, GetTempBuffer(), Format, Site);
    }


    protected virtual Tensor FetchTensorRanges(params int[] indexes)
    {
        // here in this range, we would only want to
        // display the tensors of the selected range.
        // for ex: we have larger shape:- [2, 2, 6, 3]
        // I like to imagine this in this way
        // 2x2x6 places with [3] element from left to right
            
        // when we way matrix[row, col] then matrix[row] gives tow
        // matrix[col] gives columns.
            
        // let's split the problem into three different case
        // C1: 1-D [...N]. only one possible [get N]
        // C2: 2-D NxN. two possible [N, N] 
        

        if (ShapeVector.Rank == 1)
        {
            if (indexes.Length >= 2) throw new Exception($"Index out of range. For: [{string.Join(" ", indexes)}]");
            
            object? val = GetTempBuffer().GetValue(indexes[0]);
            // we return a separate new object from that parent tensor 
            
            Array arr;

            if (val is int i)
                arr = new int[] { i };
            else if (val is long l)
                arr = new long[] { l };
            else if (val is float f)
                arr = new float[] { f };
            else if (val is double d)
                arr = new double[] { d };
            else
                throw new NotSupportedException($"Unsupported datatype: {val.GetType()}");

            var tensor = new Tensor(arr, location:Site);
            return tensor;
        }
            
        foreach (var index in indexes)
        {
        }

        return null;
    }

}
