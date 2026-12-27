using System;
using System.Diagnostics;
using ManagedEngineProj.Interop;
using ManagedEngineProj.Utils;
using Microsoft.Win32.SafeHandles;
using System.Runtime.InteropServices;

namespace ManagedEngineProj.Core;


public partial class Tensor : IDisposable
{
    public IntPtr Handle { get; set; }
    protected int Length { get; set; }
    public int[] ShapeVector { get; set; }
    private Location Site { get; set; }
    private readonly Services _services = new Services();
    private string Format { get; set; }
    protected int ElementSize { get; set; }
    public DataType DataTypes { get; protected set; }
    

    private Tensor(IntPtr handle, Location location, DataType dataType, int[] shape)
    {
        Handle = handle;
        Site = location;
        DataTypes = dataType;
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
        
        _handle = new TensorHandle(Handle, DataTypes);
        TensorScope.List?.Add(this); 
    }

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
        
        _handle = new TensorHandle(Handle, DataTypes);
        TensorScope.List?.Add(this); 
    }

    private Tensor(Array t, Location location = Location.Host)
    {
        var type = t.GetType().GetElementType()!;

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
                Handle = TensorNative.Tensor_Init((IntPtr)ptr, shape, shape.Length, Site, DataTypes);
            }
        }

        Length = shape.Length;
        ShapeVector = shape;
        Format = "G9";
        ElementSize = sizeof(float);
        
        _handle = new TensorHandle(Handle, DataTypes);
        TensorScope.List?.Add(this); 
    }

    public static Tensor Init(Array tensor, Location location = Location.Host)
    {
        return new Tensor(tensor, location);
    }
    
    
    /// <summary>
    /// Init tensor with Zeroes.
    /// </summary>
    ///
    /// <param name="shape">Shape: example (B, T, C)</param>
    /// <param name="location">Host/Device</param>
    /// <param name="dataType">Datatype</param>
    /// <returns>
    /// new Tensor() object
    /// </returns>
    public static Tensor Zeros(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32)
        => new Tensor(shape, location:location, dataType:dataType, initType:InitType.Zero);
    
    /// <summary>
    /// Init tensor with Ones.
    /// </summary>
    ///
    /// <param name="shape">Shape: example (B, T, C)</param>
    /// <param name="location">Host/Device</param>
    /// <param name="dataType">Datatype</param>
    /// <returns>
    /// new Tensor() object
    /// </returns>
    public static Tensor Ones(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32)
        => new Tensor(shape, location:location, dataType:dataType, initType:InitType.Ones);
    
    
    /// <summary>
    /// Init tensor with normal distribution.
    /// </summary>
    ///
    /// <param name="shape">Shape: example (B, T, C)</param>
    /// <param name="location">Host/Device</param>
    /// <param name="dataType">Datatype</param>
    /// <param name="stdDev">Std dev</param>
    /// <param name="center">centered around</param>
    /// <returns>
    /// new Tensor() object
    /// </returns>
    public static Tensor Normal(int[] shape, Location location = Location.Host, DataType dataType = DataType.Float32,
        float stdDev = 0.9f, float center = 0.0f)
    {
        return new Tensor(shape, location:location, dataType:dataType, initType:InitType.Normal, stdDev:stdDev, center:center);
    }
    
    /// <summary>
    /// Similar to bracket overload in C++. This creates a copy of the tensor based on the index.
    /// Each return has its own copy
    /// </summary>
    /// <returns>
    /// new Tensor() object
    /// </returns>
    public Tensor this[params int[] indexes]
    {
        get
        {
            if (Handle == IntPtr.Zero)
                return null;
            return FetchTensorRanges(indexes);;
        }
    }
    
    /*
     *  Now this is my way problem is complex I will make sure that I write it
     *  This Registry is shared by tensor objects. We need to make sure we dispose this. 
     */

    private readonly TensorHandle _handle;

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
    
    ~Tensor()
    {
        Dispose();
    }
    
    /// <summary>
    /// Overrides ToString to print the tensor in the terminal. 
    /// </summary>
    /// <returns>
    /// This returns a string that Console.WriteLine() uses.
    /// </returns>
    public override string ToString()
    {
        // we do not want anything on un-init pointers.
        if (Handle == IntPtr.Zero)
            return string.Empty;
        
        PrintTensorScreen();
        return string.Empty;
    }
    
    /// <summary>
    /// Shape of the tensor
    /// </summary>
    /// <returns>
    /// string as a shape
    /// </returns>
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
    
    protected static int TensorSize(Tensor tensor)
    {
        var totalElements = tensor.ShapeVector.Aggregate(1, (a, b) => a * b);
        
        return totalElements;
    }
}
