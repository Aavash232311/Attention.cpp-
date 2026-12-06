using System;
using System.Runtime.InteropServices;

namespace ManagedEngineProj.Interop;


internal static class LinearNative
{
    private const string Lib = "libengine.so";

    [DllImport(Lib)]
    internal static extern IntPtr Linear_Forward(IntPtr handle, IntPtr input);
    
    [DllImport(Lib)]
    internal static extern IntPtr Linear_Create(int featureIn, int featureOut, int seqLen, int batchSize, int nHeads,  int debug, int device);
}
