using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;

namespace ManagedEngineProj.Middleware;


public class Tensor<T>: IDisposable
{
    internal IntPtr Item { get; set; }
    private int Length { get; set; } = -1;
    private int[] Shape { get; set; }
    public Location Site { get; set; }
    public int precision { get; set; } = 4;
    private readonly Services _services = new Services();
    
    public Tensor(int[] shape, Location loc, ZeroInit zeroInit)
    {
        Item = TensorNative.Tensor_Create(
            shape, shape.Length, loc, zeroInit);
        Length = shape.Length;
        Shape = shape;
        Site = loc;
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
    
    public override string ToString()
    { 
        int totalElements =  Shape.Aggregate(1, (a, b) => a * b);
        var tempBuffer = new T[totalElements];
        
        var it = TensorNative.Tensor_Get(Item);
        // Marshal.Copy(it, tempBuffer, 0, totalElements);
        
        unsafe
        {
            fixed (T* dest = tempBuffer)
            {
                long byteCount = (long)totalElements * sizeof(T);

                Buffer.MemoryCopy(
                    (void*)it,
                    dest,
                    byteCount,
                    byteCount
                );
            }
        }
        
        _services.UnfoldTensor<T>(Shape, tempBuffer, precision, Site);
        // return string.Join(", ", tempBuffer);
        return String.Empty;
    }
    
    
    public void NormInit()
    {
        TensorNative.Tensor_NormalInit(Item);
    }
}