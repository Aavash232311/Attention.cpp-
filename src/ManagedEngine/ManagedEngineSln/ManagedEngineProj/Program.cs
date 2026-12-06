using System;
using ManagedEngineProj.Interop;
using System.Runtime.InteropServices;

namespace ManagedEngineProj;

public static class Program
{
    public static void Main()
    {
        IntPtr linear = LinearNative.Linear_Create(
            128, 
            256,  
            64,   
            16,   
            8,    
            0,   
            1     
        );

        Console.WriteLine($"Native object address: {linear:X}");
    }
}