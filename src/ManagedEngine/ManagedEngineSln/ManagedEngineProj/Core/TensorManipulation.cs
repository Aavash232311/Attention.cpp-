using ManagedEngineProj.Interop;
using Microsoft.Extensions.Logging.Abstractions;

namespace ManagedEngineProj.Core;

partial class Tensor
{
    public static bool IsBroadcastable(Tensor tensor1, Tensor tensor2)
    {
        var shape1 = tensor1.ShapeVector;
        var shape2 = tensor2.ShapeVector;
        var range = Math.Max(shape1.Length, shape2.Length);

        for (var i = 0; i < range; ++i)
        {
            var idx1 = shape1.Length - i - 1;
            var idx2 = shape2.Length - i - 1;

            var d1 = idx1 >= 0 ? shape1[idx1] : 1;
            var d2 = idx2 >= 0 ? shape2[idx2] : 1;

            if (d1 == d2 || d1 == 1 || d2 == 1) continue;
            return false;
        }

        return true;
    }

    private static Tensor TensorAddition(Tensor tensor1, Tensor tensor2)
    {
        if (tensor1.DataTypes != tensor2.DataTypes)
            throw new ArgumentException("Tensors must be of the same DataTypes");
        
        if (tensor1.Site != tensor2.Site)
            throw new ArgumentException("Tensors must be in the same universe (location)");
        
        if (tensor1.Site == Location.Host)
            throw new AbandonedMutexException("I am a solo old person. Right now the operation is defined only for GPU.");
        
        if (!(IsBroadcastable(tensor1, tensor2)))
            throw new ArgumentException("Tensors cannot be added.");
        
        var resTensorHandle = TensorNative.Dynamic_Tensor_Addition(
            tensor1.Handle,
            tensor2.Handle,
            tensor1.DataTypes
        );
        
        var n1 = TensorSize(tensor1);
        var n2 = TensorSize(tensor2);
        
        if (n1 > n2)
        {
            return new Tensor(resTensorHandle, tensor1.Site, tensor1.DataTypes, tensor1.ShapeVector);
        }
        
        return new Tensor(resTensorHandle, tensor2.Site, tensor2.DataTypes, tensor2.ShapeVector);
    }
    
    public static Tensor operator +(Tensor a, Tensor b)
    {
        var result = TensorAddition(a, b);

        Registry.Add(result);
        return result;
    }

}
