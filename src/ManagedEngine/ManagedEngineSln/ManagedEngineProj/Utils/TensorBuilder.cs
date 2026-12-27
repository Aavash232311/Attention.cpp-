using ManagedEngineProj.Core;
namespace ManagedEngineProj.Utils;
using ManagedEngineProj.Interop;
using System.Globalization;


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
            int idx = 0;
            for (int i = 0; i < position.Length; ++i)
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
}