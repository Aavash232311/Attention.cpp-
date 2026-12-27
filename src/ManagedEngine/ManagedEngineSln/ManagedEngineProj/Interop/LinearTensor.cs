using System.Runtime.InteropServices;
using ManagedEngineProj.Core;
using Microsoft.Win32.SafeHandles;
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

public enum OperationType {
    Add,
    Sub,
    Mul,
    Divide
};


// safe handles for unmanaged cpu/gpu memory 
// is ~Tensor() is not called then safe handle does the job
/*
 * ~SafeHandle() finalizer inside .NET
 * If the ~Tensor() is not called then .NET finalizer inside the .NET calls this part. 
 * Like a redundant autopilot system flight computers.
 */
internal sealed class TensorHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private readonly DataType _dataType;

    public TensorHandle(IntPtr ptr, DataType dataType) : base(ownsHandle: true)
    {
        _dataType = dataType;
        SetHandle(ptr);
    }
    
    internal static int Released;   

    protected override bool ReleaseHandle()
    {
        System.Threading.Interlocked.Increment(ref Released);
        TensorNative.Tensor_Destroy(handle, _dataType);
        return true;
    }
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
    internal static extern IntPtr Dynamic_Tensor_Addition(IntPtr handle1, IntPtr handle2,DataType dataType, OperationType operationType);
}
