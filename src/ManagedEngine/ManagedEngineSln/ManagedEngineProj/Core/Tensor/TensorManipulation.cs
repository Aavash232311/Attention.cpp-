using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Core.Tensor;

partial class Tensor
{
    /// <summary>
    /// IsBroadcastable() checks if two tensors can be added
    /// </summary>
    ///
    ///<param name="tensor1">Tensor1</param>
    /// <param name="tensor2">Tensor2</param>
    /// <returns>
    /// boolean 
    /// </returns>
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

    private static Tensor TensorOperation(Tensor tensor1, Tensor tensor2, OperationType operationType)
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
            tensor1.DataTypes,
            operationType
        );
        
        var n1 = TensorSize(tensor1);
        var n2 = TensorSize(tensor2);
        
        if (n1 > n2)
        {
            return new Tensor(resTensorHandle, tensor1.Site, tensor1.DataTypes, tensor1.ShapeVector);
        }
        
        return new Tensor(resTensorHandle, tensor2.Site, tensor2.DataTypes, tensor2.ShapeVector);
    }
    
    // overloaded operator tensor operations 
    private static Tensor TensorMathOnOverload(Tensor tensorA, object b, OperationType operationType)
    {
        var datatype = tensorA.DataTypes;
        // based on the data type of tensor
        // initialize the tensor and then perform the mathematical operation


        if (datatype == DataType.Float32 && b is float floatB)
        {
            using var tensor = Tensor.Init(new float[] {floatB}, location:tensorA.Site);
            var result = TensorOperation(tensor, tensorA, operationType);
            return result;
        }else if (datatype == DataType.Float64 && b is double doubleB)
        {
            using var tensor = Tensor.Init(new double[] {doubleB}, location:tensorA.Site);
            var result = TensorOperation(tensor, tensorA, operationType);
            return result;
        }else if (datatype == DataType.Int32 && b is int intB)
        {
            using var tensor = Tensor.Init(new int[] { intB }, location:tensorA.Site);
            var result = TensorOperation(tensor, tensorA, operationType);
            return result;
        }
        else if (datatype == DataType.Int64 && b is long longB)
        {
            using var tensor = Tensor.Init(new long[] { longB }, location: tensorA.Site);
            var result = TensorOperation(tensor, tensorA, operationType);
            return result;
        }
        else
        {
            throw new Exception($"Tensor operation must fall under same datatype: {datatype}");
        }
    }
    
    public static Tensor operator +(Tensor tensorA, object b) => TensorMathOnOverload(tensorA, b, OperationType.Add);
    public static Tensor operator -(Tensor tensorA, object b) => TensorMathOnOverload(tensorA, b, OperationType.Sub);
    public static Tensor operator *(Tensor tensorA, object b) => TensorMathOnOverload(tensorA, b, OperationType.Mul);
    public static Tensor operator /(Tensor tensorA, object b) => TensorMathOnOverload(tensorA, b, OperationType.Divide);
    
    public static Tensor operator +(object a, Tensor b) => TensorMathOnOverload(b, a, OperationType.Add);
    public static Tensor operator -(object a, Tensor b) => TensorMathOnOverload(b, a, OperationType.Sub);
    public static Tensor operator *(object a, Tensor b) => TensorMathOnOverload(b, a, OperationType.Mul);
    public static Tensor operator /(object a, Tensor b) => TensorMathOnOverload(b, a, OperationType.Divide);
    
    public static Tensor operator +(Tensor a, Tensor b) => TensorOperation(a, b, OperationType.Add);
    public static Tensor operator -(Tensor a, Tensor b) => TensorOperation(a, b, OperationType.Sub);
    public static Tensor operator *(Tensor a, Tensor b) => TensorOperation(a, b, OperationType.Mul);
    public static Tensor operator /(Tensor a, Tensor b) => TensorOperation(a, b, OperationType.Divide);

}
