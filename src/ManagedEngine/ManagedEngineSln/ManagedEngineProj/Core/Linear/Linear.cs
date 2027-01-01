using ManagedEngineProj.Interop;
namespace ManagedEngineProj.Core.Linear;
using ManagedEngineProj.Utils;

using ManagedEngineProj.Core.Tensor;

/// <summary>
/// We want this high level control to be more flexible than C++.
/// Here weight sum output is a memory buffer that can be created based on the users need.
/// We try to wrap this in a class. Created if not created and re-use that memory buffer.
/// I am seeing torch's approach for reference. Again, these design choices forces me to think. 
/// </summary>
public partial class LinearModule: IDisposable
{
    public IntPtr Handle { get; set; }
    public int FeatureIn { get; set; }
    public int FeatureOut { get; set; }
    public FloatDataType DataType { get; set; }
    private Location Site { get; set; } = Location.Device;
    private string Format { get; set; }
    
    private readonly LinearHandle _handle;
    private readonly Services _services = new Services();
    
    // Here we will pass in the tensor. 
    // of which the last dimension of the tensor must equal the channel
    // dimension because the bias will be added in each of element of the tensor.
    // First implement the forward pass logic here then we will work on re-shapping
    // in the tensor class not on the linear class
    public Tensor Forward(Tensor x)
    {
        var lastDimTensor = x.ShapeVector[^1];
        if (lastDimTensor != FeatureOut)
        {
            throw new Exception("The tensor cannot be forwarded.");
        }
        // Creates that weighted sum buffer. Example (B, T, feature_out)
        var tensor = LinearNative.Forward_Linear(x.Handle, Handle, DataType);
        // (B,T,C) is the shape of the tensor for example. 
        // feature in, feature out are the two parameters we have. 
        // (B, T, feature_out) is the dimension of the forward passed tensor
        // buffer is initialized once here and then we re-use that logic.
        
        // Whatever (I know what I am doing sometime I need assistance) 
        // In larger codebases even 3 line change can take time. 
        
        
        x.ShapeVector[^1] = FeatureOut;
        var shape = x.ShapeVector;
        var outputType = DataType switch
        {
            FloatDataType.Float32 => Interop.DataType.Float32,
            FloatDataType.Float64 => Interop.DataType.Float64,
            _ => throw new NotSupportedException()
        };
        return new Tensor(tensor, location:Site, outputType, shape);
    }
    
    public LinearModule(int fIn, int fOut, FloatDataType dataType = FloatDataType.Float32)
    {
        FeatureIn = fIn;
        FeatureOut = fOut;
        
        Handle =  LinearNative.Create_Linear(fIn, fOut, dataType);
        _handle = new LinearHandle(Handle, dataType);
        DataType = dataType;
        
        // for this init of weight and bias. I want only two types of float 32 and 64.
        var format = DataType switch
        {
            FloatDataType.Float32 => "G9",
            FloatDataType.Float64 => "G17",
            _ => throw new NotSupportedException()
        };
        
        Format = format;
    }
    
    public void Dispose()
    {
        if (Handle != IntPtr.Zero)
        {
            _handle.Dispose(); 
            Handle = IntPtr.Zero;
        }

        // not running this object's cleanup as disposer cleanup 
        GC.SuppressFinalize(this);
        
    }
}
