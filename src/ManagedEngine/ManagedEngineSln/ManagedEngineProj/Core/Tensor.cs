using System;
using System.Diagnostics;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;
using System.Runtime.InteropServices;

namespace ManagedEngineProj.Core;


public partial class Tensor : IDisposable
{
    private IntPtr Handle { get; set; }
    protected int Length { get; set; }
    private int[] ShapeVector { get; set; }
    private Location Site { get; set; }
    private DataType DataTypes { get; set; }
    private readonly Services _services = new Services();
    private string Format { get; set; }
    protected int ElementSize { get; set; }
    

    private Tensor(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32,
        InitType initType = InitType.Rand, float stdDev = 0.9f, float center = 0.0f)
    {
        Handle = TensorNative.Tensor_Create(shape, shape.Length, location, initType, dataType, stdDev, center);
        Length = shape.Length;
        ShapeVector = shape;
        Site = location;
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

    private Tensor(Array t, Location location = Location.Host)
    {
        Type type = t.GetType().GetElementType()!;

        Debug.Assert(
            type == typeof(int) ||
            type == typeof(long) ||
            type == typeof(float) ||
            type == typeof(double),
            "Unsupported datatype"
        );

        if (type == typeof(int))
        {
            DataTypes = DataType.Int32;
        }else if (type == typeof(long))
        {
            DataTypes = DataType.Int64;
        }else if (type == typeof(float))
        {
            DataTypes = DataType.Float32;
        }else if (type == typeof(double))
        {
            DataTypes = DataType.Float64;
        }
        Site = location;
        
        // Now we want to pass this data and create the tensor in C++
        var shape = new int[t.Rank];
        for (var i = 0; i < t.Rank; ++i)
        {
            shape[i] = t.GetLength(i);
        }
        
        unsafe
        {
            fixed (void* ptr = &MemoryMarshal.GetArrayDataReference(t))
            { 
                Handle = TensorNative.Tensor_Create_Float((IntPtr)ptr, shape, shape.Length, Site);
                Console.WriteLine($"0x{(nuint)ptr:X}");
            }
        }

        Length = shape.Length;
        ShapeVector = shape;
        Format = "G9";
        ElementSize = sizeof(float);
    }

    public static Tensor Init(Array tensor, Location location = Location.Host)
    {
        return new Tensor(tensor, location);
    }

    public static Tensor Zeros(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32)
        => new Tensor(shape, location:location, dataType:dataType, initType:InitType.Zero);
    
    public static Tensor Ones(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32)
        => new Tensor(shape, location:location, dataType:dataType, initType:InitType.Ones);


    public static Tensor Normal(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32,
        float stdDev = 0.9f, float center = 0.0f)
    {
        return new Tensor(shape, location:location, dataType:dataType, initType:InitType.Normal, stdDev:stdDev, center:center);
    }
    
    
    public string this[params int[] indexes]
    {
        get
        {
            if (Handle == IntPtr.Zero)
                return string.Empty;
            return FetchTensorRanges(indexes);;
        }
    }


    public void Dispose()
    {
        if (Handle != IntPtr.Zero)
        {
            TensorNative.Tensor_Destroy(Handle, DataTypes);
            Handle = IntPtr.Zero;
        }
        
        // not running this object's cleanup as disposer cleanup 
        GC.SuppressFinalize(this);
        
    }
    
    public override string ToString()
    {
        // we do not want anything on un-init pointers.
        if (Handle == IntPtr.Zero)
            return string.Empty;
        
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
}
