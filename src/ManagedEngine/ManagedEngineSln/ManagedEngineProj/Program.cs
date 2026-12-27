using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj;

public static class Program
{                                 
    public static void Main()
    {
        // Genuine system programming problem
        /*
         *  The garbage collection does not know the GPU/CPU memory pressure.
         * It works well for managed heap memory pressure.
         * Here we have overloads and fancy features.
         * The system design question is how do we fix it.
         */
        using var tensorScope = new TensorScope();
        using var tensor1 = Tensor.Ones([2, 2, 2], location: Location.Device, dataType: DataType.Float32);
        using var tensor2 = Tensor.Ones([2, 2, 2], location: Location.Device, dataType: DataType.Float32);
        using var tensor3 = Tensor.Ones([2, 2, 2], location: Location.Device, dataType: DataType.Float32);
        
        using var tensor4 = tensor1 + tensor2;
        
        Console.WriteLine(tensor1 +  tensor2 + tensor3);
        
        // Hang on one can be deleted by the des and one can be deleted by the reg 

        

    }
}
