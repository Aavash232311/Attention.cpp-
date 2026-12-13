using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;

namespace ManagedEngineProj.Middleware;

public class Tensor: IDisposable
{
    internal IntPtr Item { get; set; }
    
    public Tensor(int[] shape, Location loc, ZeroInit zeroInit)
    {
        Item = TensorNative.Tensor_Create(
            shape, shape.Length, loc, zeroInit);
    }
    
    public void Dispose()
    {
        if (Item != IntPtr.Zero)
        {
            TensorNative.Tensor_Free(Item);
            Item = IntPtr.Zero;
        }
        
        // not running this object's cleanup as disposer cleanup 
        GC.SuppressFinalize(this);
        
    }

    
    ~Tensor()
    {
        Dispose();
    }
    
    public Tensor(IntPtr handle)
    {
        Item = TensorNative.Tensor_Get(handle);
    }
    
    public void NormInit()
    {
        TensorNative.Tensor_NormalInit(Item);
    }
}