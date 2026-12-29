using ManagedEngineProj.Interop;
using ManagedEngineProj.Core.Tensor;
namespace ManagedEngineProj.Core.Linear;

using ManagedEngineProj.Core.Tensor;

public partial class LinearModule
{
    public override string ToString()
    {
        // we do not want anything on un-init pointers.
        if (Handle == IntPtr.Zero)
            return string.Empty;
        return string.Empty;
    }
    

    public void Weight()
    {
        // extract the tensor and then print it like the tensor we always printed.
        var tensor = LinearNative.GetLinearTensors(Handle, GetTensorType.Weight, DataType);
        var shape = new int[] {FeatureIn, FeatureOut};
        
        var buffer = _services.GetTempBuffer(tensor, shape, DataType);
        _services.UnfoldTensor(shape, buffer, Format, Site);
        Console.WriteLine("\n");
        
    }

    public void Bias()
    {
        var tensor = LinearNative.GetLinearTensors(Handle, GetTensorType.Bias, DataType);
        var shape = new int[] {FeatureOut};
        
        var buffer = _services.GetTempBuffer(tensor, shape, DataType);
        _services.UnfoldTensor(shape, buffer, Format, Site);
    }
    
}