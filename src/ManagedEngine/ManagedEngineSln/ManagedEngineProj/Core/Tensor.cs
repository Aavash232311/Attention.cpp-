using System;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;

namespace ManagedEngineProj.Core;


public partial class Tensor: IDisposable
{
    private IntPtr Handle { get; set; }
    protected int Length { get; set; }
    private int[] ShapeVector { get; set; }
    private Location Site { get; set; }
    private DataType DataTypes { get; set; }
    private readonly Services _services = new Services();
    private string Format { get; set; }
    protected int ElementSize { get; set; }

    public Tensor(int[] shape, Location loc, ZeroInit zeroInit, DataType dataType = DataType.Float32)
    {
        Handle = TensorNative.Tensor_Create(
            shape, shape.Length, loc, zeroInit, dataType);
        Length = shape.Length;
        ShapeVector = shape;
        Site = loc;
        DataTypes = dataType;

        var format = dataType switch
        {
            DataType.Float32 => "G9",
            DataType.Float64 => "G17",
            DataType.Int32 => "G",
            DataType.Int64 => "G",
            _ => throw new NotSupportedException()
        };

        var elementSize = dataType switch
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
    
    public string this[params int[] indexes]
    {
        get
        {
            // here in this range, we would only want to
            // display the tensors of the selected range.
            // for ex: we have larger shape:- [2, 2, 6, 3]
            // I like to imagine this in this way
            // 2x2x6 places with [3] element from left to right
            
            // when we way matrix[row, col] then matrix[row] gives tow
            // matrix[col] gives columns.
            
            
            foreach (var index in indexes)
            {
                
                Console.Write(index + " ");
            }
            
            return string.Empty;
        }
        set { }
    }


    public void Dispose()
    {
        if (Handle != IntPtr.Zero)
        {
            TensorNative.Tensor_Free(Handle);
            Handle = IntPtr.Zero;
        }
        
        // not running this object's cleanup as disposer cleanup 
        GC.SuppressFinalize(this);
        
    }
    
    public override string ToString()
    {
        PrintTensorScreen();
        return string.Empty;
    }
    
    public string Shape
    {
        get
        {
            Console.Write("Tensor([");
            Console.Write(string.Join(", ", ShapeVector));
            Console.WriteLine($"], location={Site})");
            return string.Empty;
        }
    }
    
    ~Tensor()
    {
        Dispose();
    }
    
    public void NormInit()
    {
        TensorNative.Tensor_NormalInit(Handle, DataTypes);
    }
}
