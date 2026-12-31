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
    

    public Tensor Weight()
    {
        var tensor = LinearNative.GetLinearTensors(Handle, GetTensorType.Weight, DataType);
        var shape = new int[] {FeatureIn, FeatureOut};
        return new Tensor(tensor, location:Site, DataTypeBase(), shape);
    }

    private DataType DataTypeBase()
    {
        DataType dataType = DataType == FloatDataType.Float32 ? Interop.DataType.Float32 : Interop.DataType.Float64;
        return dataType;

    }

    public Tensor Bias()
    {
        var tensor = LinearNative.GetLinearTensors(Handle, GetTensorType.Bias, DataType);
        var shape = new int[] {FeatureOut};
        return new Tensor(tensor, location:Site, DataTypeBase(), shape);
    }
    
}