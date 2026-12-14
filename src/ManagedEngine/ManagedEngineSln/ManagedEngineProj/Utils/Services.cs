namespace ManagedEngineProj.Utils;

public class Services
{
    /*
     * int[] d = { 4, 5, 6 };
     * You go from left to right in depth.
     * And, simply list them as a matrix.
     *
     * Note:- we can always open a thread for something like this. Which would be a topic for another day.
     */

    private int _precision { get; set; } = 3;

    private void DiveDimension(int depth, int maxDepth, int position, int[] positionVector, int[] shape, float[] tensor)
    {
        if (depth == maxDepth)
        {
            // Console.WriteLine($"Position: {position} Got called {depth} times");
            return;
        }
        // Console.WriteLine($"Pos: {position} called {depth} times");
        
        // getting invoked n times for dimension d and updating a vector is a different thing
        // here update vector
        for (int i = 0; i < maxDepth; ++i)
        {
            positionVector[position] = i;   
            // for current iteration "positionVector" is the coordinate for n-dimension array.
            // Let's try to unfold this in my mind. I like to learn that's all. 
            
            // We have (B, T, C) tensor
            // int idx = b * (T, C) + (t * C) + c
            // I have used this many times in kernel launch. 
            int idx = 0;
            // steps is loop over that position 
            for (int btc = 0; btc < positionVector.Length; ++btc)
            {
                // for example [1, 2, 3] is the current coord
                // we will use LinQ to agg 
                var partial = positionVector[btc] * shape.Skip(btc + 1).Aggregate(1, (a, b) => a * b);
                idx += partial;
            }

            if (0 <= idx && idx < tensor.Length)
            {
                Console.Write($"{tensor[idx].ToString($"F{_precision}")} ");
            }

            // Console.WriteLine(string.Join(", ", positionVector));
            //
            DiveDimension(depth + 1, maxDepth, position, positionVector, shape, tensor);
        }
        
        Console.WriteLine();
    }
    public void UnfoldTensor(int[] shape, float[] elem, int precision)
    {
        // Here for each dimension 4, 5, 6 we will create a recursive call again
        // remember this is like a interface does not matter, all the heavy calculation are
        // done by a cuda kernel. I am getting old, and sometimes I forget lots of things.
        
        _precision = precision;
        
        // my knowledge for this skipping math is we need this ijk...n position 
        var positionCounter = new int[shape.Length];
        for (int i = 0; i < shape.Length; ++i)
        {
            DiveDimension(0, shape[i], i, positionCounter, shape, elem);
        }
    }
}