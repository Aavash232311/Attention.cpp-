using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;

namespace ManagedEngineProj.Core.Linear;

/// <summary>
/// We want this high level control to be more flexible than C++.
/// Here weight sum output is a memory buffer that can be created based on the users need.
/// We try to wrap this in a class. Created if not created and re-use that memory buffer.
/// I am seeing torch's approach for reference. Again, these design choices forces me to think. 
/// </summary>

public partial class LinearModule: IDisposable
{
    private IntPtr Handle { get; set; }
    public int FeatureIn { get; set; }
    public int FeatureOut { get; set; }
    public FloatDataType DataType { get; set; }
    private Location Site { get; set; } = Location.Device;
    private string Format { get; set; }
    
    private readonly LinearHandle _handle;
    private readonly Services _services = new Services();
    
    private LinearModule(int fIn, int fOut, FloatDataType dataType = FloatDataType.Float32)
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

    public static LinearModule Linear(int fIn, int fOut, FloatDataType dataType = FloatDataType.Float32)
    {
        return new LinearModule(fIn, fOut, dataType);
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