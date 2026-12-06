using System.Runtime.InteropServices;

namespace ManagedEngineProj.Interop;

internal static class TensorNative
{
    private const string Lib = "libengine.so";
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Create([In] int[] shape, int offset, int location, int zeroInit);

    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Get(IntPtr handle);
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_NormalInit(IntPtr handle);
}