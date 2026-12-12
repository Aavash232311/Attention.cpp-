using System.Runtime.InteropServices;
using ManagedEngineProj.Middleware;

namespace ManagedEngineProj.Interop;


public enum ZeroInit 
{
  Zero,
  None
};

public enum Location
{
    Host,
    Device
}

internal static class TensorNative
{
    private const string Lib = "libengine.so";
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Create([In] int[] shape, int offset, Location location, ZeroInit zeroInit);

    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Get(IntPtr handle);
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_NormalInit(IntPtr handle);
    
    [DllImport(Lib)]
    internal static extern void Tensor_Free(IntPtr ptr);
}