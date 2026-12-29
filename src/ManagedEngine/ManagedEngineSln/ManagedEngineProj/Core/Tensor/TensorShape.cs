using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Core.Tensor;

public partial class Tensor
{
    
    /// <summary>
    /// This is utility that helps us to print tensor.
    /// </summary>
    protected virtual void PrintTensorScreen()
    {
        var buffer = _services.GetTempBuffer(Handle, ShapeVector, DataTypes);
        _services.UnfoldTensor(ShapeVector,  buffer, Format, Site);
    }
    
    /// <summary>
    /// Bracket overload of fetching the tensor using ranges.
    /// </summary>
    /// <param name="indexes">Example: [1, 2, 3, ... N]</param>
    protected virtual Tensor FetchTensorRanges(params int[] indexes)
    {
        var arr = _services.GetTempBuffer(Handle, ShapeVector, DataTypes);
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
