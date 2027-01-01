using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace ManagedEngineProj.Interop;

public enum GetTensorType {
    Weight,
    Bias
};

public enum FloatDataType
{
    Float32,
    Float64,
};


internal sealed class LinearHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private readonly FloatDataType _dataType;

    public LinearHandle(IntPtr handle, FloatDataType dataType) : base(ownsHandle: true)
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
    internal static extern IntPtr Create_Linear(int featureIn, int featureOut, FloatDataType dataType);
    
    [DllImport(Lib)]
    internal static extern void Free_Linear(IntPtr handle, FloatDataType dataType);

    [DllImport(Lib)] // Here the IntPtr is a tensor object.
    internal static extern IntPtr GetLinearTensors(IntPtr handle, GetTensorType getTensorType, FloatDataType dataType);
    
    //*
    // Since weighted sum is a tensor inside of a Linear object in the
    // Mighty C++ language. And it's a unique pointer object
    // So when the Linear is destroyed in tensor is also destroyed. 
    // Now C#'s safe handle will treat this as an unsafe memory that needs to be freed.
    // and we might try to double free that tensor that no longer exists. 
    [DllImport(Lib)]
    internal static extern IntPtr Forward_Linear(IntPtr tensorHandle, IntPtr linearHandle, FloatDataType dataType);
    
}
