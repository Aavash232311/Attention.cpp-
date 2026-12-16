using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;

namespace ManagedEngineProj.Middleware;


public class Tensor: IDisposable
{
    private IntPtr Item { get; set; }
    private int Length { get; set; }
    private int[] Shape { get; set; }
    private Location Site { get; set; }
    private DataType DataTypes { get; set; }
    private readonly Services _services = new Services();
    private string Format { get; set; }
    private int ElementSize { get; set; }
    
    public Tensor(int[] shape, Location loc, ZeroInit zeroInit, DataType dataType = DataType.Float32)
    {
        Item = TensorNative.Tensor_Create(
            shape, shape.Length, loc, zeroInit, dataType);
        Length = shape.Length;
        Shape = shape;
        Site = loc;
        DataTypes = dataType;
        
        string format = dataType switch
        {
            DataType.Float32 => "G9",
            DataType.Float64 => "G17",
            DataType.Int32   => "G",
            DataType.Int64   => "G",
            _ => throw new NotSupportedException()
        };

        int elementSize = dataType switch
        {
            DataType.Float32 => sizeof(float),
            DataType.Float64 => sizeof(double),
            DataType.Int32 => sizeof(int),
            DataType.Int64 => sizeof(long),
            _ => throw new NotSupportedException()
        };
        
        Format = format;
        ElementSize = elementSize;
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
        int totalElements = Shape.Aggregate(1, (a, b) => a * b);

        Array tempBuffer = DataTypes switch
        {
            DataType.Float32 => new float[totalElements],
            DataType.Float64 => new double[totalElements],
            DataType.Int32 => new int[totalElements],
            DataType.Int64 => new long[totalElements],
            _ => throw new NotSupportedException()
        };

        var data = TensorNative.Tensor_Get(Item, DataTypes);
        if (data == IntPtr.Zero)
            throw new InvalidOperationException($"Native tensor copy failed for {DataTypes}.");

        try
        {
            switch (DataTypes)
            {
                case DataType.Float32:
                    Marshal.Copy(data, (float[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Float64:
                    Marshal.Copy(data, (double[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Int32:
                    Marshal.Copy(data, (int[])tempBuffer, 0, totalElements);
                    break;

                case DataType.Int64:
                    Marshal.Copy(data, (long[])tempBuffer, 0, totalElements);
                    break;
            }
        }
        finally
        {
            TensorNative.Tensor_Free(data);
        }
        _services.UnfoldTensor(Shape, tempBuffer, Format, Site);
        return string.Empty;
    }
    
    public void NormInit()
    {
        TensorNative.Tensor_NormalInit(Item, DataTypes);
    }
}
