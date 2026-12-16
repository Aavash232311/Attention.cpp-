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

public enum DataType
{
    Int32,
    Int64,
    Float32,
    Float64,
}

internal static class TensorNative
{
    private const string Lib = "libengine.so";
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Create([In] int[] shape, int offset, Location location, ZeroInit zeroInit, DataType dataType);

    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Get(IntPtr handle, DataType dataType);
    
    [DllImport(Lib)]
    internal static extern IntPtr Tensor_NormalInit(IntPtr handle, DataType dataType);
    
    [DllImport(Lib)]
    internal static extern void Tensor_Free(IntPtr ptr);
}
