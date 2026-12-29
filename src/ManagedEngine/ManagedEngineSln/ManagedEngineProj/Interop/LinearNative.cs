using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace ManagedEngineProj.Interop;

public enum GetTensorType {
    Weight,
    Bias
};

internal sealed class LinearHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private readonly DataType _dataType;

    public LinearHandle(IntPtr handle, DataType dataType) : base(ownsHandle: true)
    {
        _dataType = dataType;
        SetHandle(handle);
    }

    internal static int Released;

    protected override bool ReleaseHandle()
    {
        System.Threading.Interlocked.Increment(ref Released);
        
        LinearNative.Free_Linear(handle, _dataType);
        return true;
    }
}

internal static class LinearNative
{
    private const string Lib = "libengine.so";
    
    [DllImport(Lib)]
    internal static extern IntPtr Create_Linear(int featureIn, int featureOut, DataType dataType);
    
    [DllImport(Lib)]
    internal static extern void Free_Linear(IntPtr handle, DataType dataType);

    [DllImport(Lib)] // Here the IntPtr is a tensor object.
    internal static extern IntPtr GetLinearTensors(IntPtr handle, GetTensorType getTensorType, DataType dataType);
}