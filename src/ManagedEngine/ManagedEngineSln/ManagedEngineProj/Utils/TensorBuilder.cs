using ManagedEngineProj.Core;
using ManagedEngineProj.Interop;
using System.Globalization;
using System.Runtime.InteropServices;

namespace ManagedEngineProj.Utils;

partial class Services
{
     /*
     * int[] d = { 4, 5, 6 };
     * You go from left to right in depth.
     * And, simply list them as a matrix.
     *
     * Note:- we can always open a thread for something like this. Which would be a topic for another day.
     */
    private string Format { get; set; } = string.Empty;

    private void ShapeDepth(int[] shape, int[] position, Array elem, int depth)
    {
        // shape {4, 5, 6}
        // position {Shape.Length}
        // lets say for each of 4 children it visits 5 children and for each of 5 children it visits their 6 children.
        // we will borrow similar logic what I used to write pre-ai era for game arrow key movement
        // I did this on old days pre-ai very often epically for rendering complex ui in vanilla js, now that I am old sometimes this trips me.
        if (depth == shape.Length)
        {
            // iterate over that position, and then we will do one thing is calculated the index in that cont mem loc
            // (B, T, C) = b * (T*C) + T*(c) + c
            var idx = 0;
            for (var i = 0; i < position.Length; ++i)
            {
                var partial = position[i] * shape.Skip(i + 1).Aggregate(1, (x, y) => x * y);
                idx += partial;
            }
            
            Console.Write($"{((IFormattable)elem.GetValue(idx)!).ToString(Format, CultureInfo.InvariantCulture)}");
            return;
        }
        Console.Write("[");
        // for each dimension we have
        for (int i = 0; i < shape[depth]; ++i)
        {
            position[depth] = i;   
            // let's say here for each of the 4 we visit 5 elements, shape[1] = 5
            
            ShapeDepth(shape, position, elem,depth + 1);
            
            if (i < shape[depth] - 1)
            {
                Console.Write(", ");
                // at the very end of the depth, depth = equal to the shape we break the line
                if (depth < shape.Length - 1)
                {
                    Console.WriteLine(" ");
                    Console.Write(new string(' ', "Avash".Length + depth + 1));
                }
            }
        }
        
        Console.Write("]");
    }
    
    // My mental model of tensors is like stacked up matrix
    // for 4x5 matrix each cell has 6 elem for example
    // now the dimension of matrix is agg everything except last one
    // I am not sure but for each dimension torch adds one bracket there "[]"
    public void UnfoldTensor(int[] shape, Array elem, string format, Location loc)
    {
        Format = format;

        var positionCounter = new int[shape.Length];
        Console.Write($"tensor([ ");
        ShapeDepth(shape, positionCounter, elem, 0);
        Console.Write($"] location={loc})");
    }
    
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
    public Array GetTempBuffer(IntPtr handle, int[] shapeVector, DataType dataTypes)
    {
        var totalElements = shapeVector.Aggregate(1, (a, b) => a * b);

        Array tempBuffer = dataTypes switch
        {
            DataType.Float32 => new float[totalElements],
            DataType.Float64 => new double[totalElements],
            DataType.Int32 => new int[totalElements],
            DataType.Int64 => new long[totalElements],
            _ => throw new NotSupportedException()
        };

        var data = TensorNative.Tensor_Get(handle, dataTypes);
        if (data == IntPtr.Zero)
            throw new InvalidOperationException($"Native tensor copy failed for {dataTypes}.");

        try
        {
            switch (dataTypes)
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
    
    private bool CanReShape(int[] shape, int[] purposedShape)
    {
        var shapeElement = shape.Aggregate(1, (a, b) => a * b);
        var purposedShapeElement = purposedShape.Aggregate(1, (a, b) => a * b);
        return shapeElement == purposedShapeElement;
    }
}