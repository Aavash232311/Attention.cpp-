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
}