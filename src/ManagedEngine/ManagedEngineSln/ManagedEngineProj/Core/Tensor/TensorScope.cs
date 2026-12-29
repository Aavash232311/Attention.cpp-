namespace ManagedEngineProj.Core.Tensor;



/// <summary>
/// Here we want to free the Tensor based on the cpu/gpu
/// memory pressure. In a heavy environment this unfreed memory can take up space.
/// </summary>
public sealed class TensorScope: IDisposable
{
    public static List<Tensor>? List;

    public TensorScope()
    {
        List = new List<Tensor>();
    }

    public void Dispose()
    {
        foreach (var t in List!)
        {
            t.Dispose();
        }
        List = null;
    }
}