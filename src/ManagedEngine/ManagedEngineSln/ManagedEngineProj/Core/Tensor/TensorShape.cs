using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Core.Tensor;

public partial class Tensor
{
    /// <summary>
    /// Our C# framework here manages tensor operations while leaving heavy part on C++ side.
    /// This fetches flat cont array based on the tensor specified datatypes on a temp buffer.
    /// </summary>
    /// <remarks>
    /// Tensor_Get is going to return the separate copy of the tensor
    ///  in CPU side. And then that buffer needs to be freed. 
    /// </remarks>
    ///
    /// <remarks>
    /// THIS DOES NOT FREE'S THE TENSOR OBJECT ITSELF.
    /// </remarks>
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
    
    /// <summary>
    /// This is utility that helps us to print tensor.
    /// </summary>
    protected virtual void PrintTensorScreen()
    {
        _services.UnfoldTensor(ShapeVector, GetTempBuffer(), Format, Site);
    }
    
    /// <summary>
    /// Bracket overload of fetching the tensor using ranges.
    /// </summary>
    /// <param name="indexes">Example: [1, 2, 3, ... N]</param>
    protected virtual Tensor FetchTensorRanges(params int[] indexes)
    {
        var arr = GetTempBuffer();
        var partial = 0;
        
        /*
         * (B, T, C)
         *  idx =  b * (T * C) + t * C
         */

        for (int i = 0; i < ShapeVector.Length; ++i)
        {
            if (i > indexes.Length -1) break;
            partial += indexes[i] * ShapeVector.Skip(i + 1).Aggregate(1, (x, y) => x * y);

        }

        var start = partial;
        var offset = ShapeVector[^1] - 1;
        // if this is the least dimension then no offset, we get the scaler value
        if (indexes.Length == ShapeVector.Length)
        {
            offset = 0;
        }
        
        var end  = partial + offset;
        var newArrayElements = end - start  +1;
        Array newFetchedArray = DataTypes switch
        {
            DataType.Float32 => new float[newArrayElements],
            DataType.Float64 => new double[newArrayElements],
            DataType.Int32 => new int[newArrayElements],
            DataType.Int64 => new long[newArrayElements],
            _ => throw new NotSupportedException()
        };
        try
        {
            Array.Copy(arr, start, newFetchedArray, 0, end - start + 1);
        }
        catch (Exception ex)
        {
            throw new Exception("Index out of bound");
        }

        return new Tensor(newFetchedArray, location:Site);
    }

}
