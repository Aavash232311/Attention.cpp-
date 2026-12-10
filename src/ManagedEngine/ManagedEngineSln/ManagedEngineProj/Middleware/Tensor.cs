using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Middleware;

public class Tensor
{
    internal IntPtr Item { get; }

    internal Tensor(IntPtr handle)
    {
        Item = handle;
    }

    public static Tensor Get(IntPtr handle)
    {
        var tensorHandle = TensorNative.Tensor_Get(handle);
        return new Tensor(tensorHandle);
    }

    public static Tensor Create([In] int[] shape, Location loc, ZeroInit zeroInit)
    {
        var create = TensorNative.Tensor_Create(shape, shape.Length,loc, zeroInit);
        return new Tensor(create);
    }

    public static void NormInit(IntPtr handle)
    {
        TensorNative.Tensor_NormalInit(handle);
    }
}