using System.Runtime.InteropServices;
using ManagedEngineProj.Core;

namespace ManagedEngineProj.Interop;


public enum ZeroInit 
{
  Zero,
  None
};


enum InitType
{
    Zero,
    Ones,
    Rand,
    Normal,
    Raw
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
    internal static extern IntPtr Tensor_Create([In] int[] shape, int offset, Location location, InitType initType, DataType dataType, float stdDev, float center);

    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Init(IntPtr ptr, [In] int[] shape, int shapeOffset, Location location, DataType dataType);

    [DllImport(Lib)]
    internal static extern IntPtr Tensor_Get(IntPtr handle, DataType dataType);
    
    [DllImport(Lib)]
    internal static extern void Tensor_Free(IntPtr ptr);

    [DllImport(Lib)]
    internal static extern void Tensor_Destroy(IntPtr handle, DataType dataType);
    
    [DllImport(Lib)]
    internal static extern IntPtr Dynamic_Tensor_Addition(IntPtr handle1, IntPtr handle2,DataType dataType);
}
