#include <iostream>
#include <cuda_runtime.h>
#include "./utils.hpp"
#include <cstdint>

/**
 * @class showHashMap
 * @brief prints hash map ket and value
 *
 * @param encoded_input: pass in the hash map
 */
void Utility::showHashMap(
    const std::vector<std::unordered_map<char, int>> &encoded_input)
{
    for (const auto & i : encoded_input)
    {
        for (const auto &[fst, snd] : i)
        {
            std::cout << "  Key: " << fst << " -> Value: " << snd << std::endl;
        }
    }
}

/**
 * @class showVector
 * @brief Prints 1D vector data structure
 *
 * @param arr: pass in the vector
 */
template <typename T>
void Utility::showVector(std::vector<T> &arr)
{
    for (size_t i = 0; i < arr.size(); i++)
    {
        std::cout << arr[i] << " ";
    }
    std::cout << "\n";
}

/**
 * @class Print2DVector
 * @brief Prints 2D vector data structure
 *
 * @param vec: pass in the vector
 * @param shape_only: bool shows the shape of the vector as if it was a tensor
 */
template <typename T>
void Utility::Print2DVector(const std::vector<std::vector<T>> &vec, const bool shape_only)
{

    if (shape_only == false)
    {
        for (const auto &row : vec)
        {
            for (const auto &value : row)
            {
                std::cout << value << " ";
            }

            std::cout << '\n';
        }
    }
    const std::string shapeAnnotation = shape_only == false ? "\n] Shape: (" : "Shape: (";

    std::cout << shapeAnnotation
              << vec.size()
              << ", "
              << (vec.empty() ? 0 : vec[0].size())
              << ")\n";
}

/**
 * @class Print3DVector
 * @brief Prints 3D vector data structure
 *
 * @param vec: pass in the vector
 * @param shape_only: bool shows the shape of the vector as if it was a tensor
 */
template <typename T>
void Utility::Print3DVector(const std::vector<std::vector<std::vector<T>>> &vec, const bool shape_only)
{
    if (!shape_only)
    {
        for (const auto &matrix : vec)
        {
            for (const auto &row : matrix)
            {
                for (const auto &value : row)
                {
                    std::cout << value << " ";
                }

                std::cout << '\n';
            }

            std::cout << '\n';
        }
    }

    const std::string shapeAnnotation =
        shape_only ? "Shape: (" : "\nShape: (";

    std::cout << shapeAnnotation
              << vec.size()
              << ", "
              << (vec.empty() ? 0 : vec[0].size())
              << ", "
              << ((vec.empty() || vec[0].empty()) ? 0 : vec[0][0].size())
              << ")\n";
}

/**
 * @class print_vector
 * @brief Prints vector data structure
 *
 * @param vec: pass in the vector
 *
 */
template <typename T>
void Utility::print_vector(const std::vector<T> &vec)
{
    std::cout << "[";
    for (int i = 0; i < vec.size(); i++)
    {
        std::cout << vec[i];
        std::cout << ", ";
    }
    std::cout << "]\n";
}

/**
 * @class printFlatArray2D
 * @brief Prints flat memory strip as if it was a tensor
 *
 * @param arr pointer address
 * @param seq_len 1
 * @param d_model 2
 * @param pointer_type
 *
 */
template <typename T>
void Utility::printFlatArray2D(const T *arr, const int seq_len, const int d_model, const std::string& pointer_type)
{

    T *h_arr = static_cast<T *>(malloc(seq_len * d_model * sizeof(T)));
    if (pointer_type == "device")
    {
        cudaMemcpy(h_arr, arr, seq_len * d_model * sizeof(T), cudaMemcpyDeviceToHost);
        arr = h_arr;
    }

    printf("tensor([\n");
    for (int r = 0; r < seq_len; r++)
    {
        const int M = 16;
        if (r == M && seq_len > M * 2)
        {
            printf("  ...,\n");
            r = seq_len - M;
        }
        printf("  [");
        for (int c = 0; c < d_model; c++)
        {
            if (c == M && d_model > M * 2)
            {
                printf("..., ");
                c = d_model - M;
            }
            printf("%g%s", static_cast<double>(arr[r * d_model + c]), c < d_model - 1 ? ", " : "");
        }
        printf("],\n");
    }
    printf("], shape=[%d, %d])\n", seq_len, d_model);

    if (pointer_type == "device")
    {
        free(h_arr);
    }
}

vector<vector<float>> Utility::lastDimHostToVector(const float *tensor, const int A, const int B, const int C)
{
    vector<vector<float>> vectorList;
    vectorList.reserve(A * B); // this is a 2d shape, row = list of vocab

    for (int row = 0; row < A; ++row)
    {
        for (int col = 0; col < B; ++col)
        {
            vector<float> vec;
            vec.reserve(C);

            for (int elem = 0; elem < C; ++elem)
            {
                const int idx = row * B * C + col * C + elem;
                vec.push_back(tensor[idx]);
            }

            vectorList.push_back(vec);
        }
    }

    return vectorList;
}

/**
 * @class printFlatArray3D
 * @brief Prints flat memory strip as if it was a tensor
 *
 * @param arr generic pointer address
 * @param seq_len
 * @param batch_size
 * @param embed_dim
 *
 * @param show_last_dim bool shows the last dim
 * @param pointer_type
 *
 * @note Known issue something is wrong here, I noticed that when using this it sometimes crashes next time that happens
 * I will take a look at this one right here.
 */
template <typename T>
void Utility::printFlatArray3D(const T *arr, const int seq_len, const int batch_size, const int embed_dim, const bool show_last_dim, const std::string& pointer_type)
{

    T *h_arr = nullptr;
    if (pointer_type == "device")
    {
        h_arr = static_cast<T *>(malloc(seq_len * batch_size * embed_dim * sizeof(T)));
        cudaMemcpy(h_arr, arr, seq_len * batch_size * embed_dim * sizeof(T), cudaMemcpyDeviceToHost);
        arr = h_arr;
    }

    constexpr int M = 1024;

    printf("tensor([\n");
    for (int r = 0; r < seq_len; r++)
    {
        if (r == M && seq_len > M * 2)
        {
            printf("  ...,\n");
            r = seq_len - M;
        }
        printf("  [\n");
        for (int c = 0; c < batch_size; c++)
        {
            if (c == M && batch_size > M * 2)
            {
                printf("    ...,\n");
                c = batch_size - M;
            }
            printf("    [");
            for (int e = 0; e < embed_dim; e++)
            {
                if (e == M && embed_dim > M * 2)
                {
                    printf("..., ");
                    e = embed_dim - M;
                }
                printf("%g%s", static_cast<double>(arr[r * batch_size * embed_dim + c * embed_dim + e]), e < embed_dim - 1 ? ", " : "");
            }
            printf("],\n");
        }
        printf("  ],\n");
    }
    printf("], shape=[%d, %d, %d])\n", seq_len, batch_size, embed_dim);

    if (show_last_dim)
    {
        printf("\nlast_dim (embed_dim=%d):\n", embed_dim);
        for (int r = 0; r < seq_len; r++)
        {
            if (r == M && seq_len > M * 2)
            {
                printf("  ...\n");
                r = seq_len - M;
            }
            for (int c = 0; c < batch_size; c++)
            {
                if (c == M && batch_size > M * 2)
                {
                    printf("  ...\n");
                    c = batch_size - M;
                }
                printf("  [%d][%d] -> [", r, c);
                for (int e = 0; e < embed_dim; e++)
                {
                    if (e == M && embed_dim > M * 2)
                    {
                        printf("..., ");
                        e = embed_dim - M;
                    }
                    printf("%g%s", static_cast<double>(arr[r * batch_size * embed_dim + c * embed_dim + e]), e < embed_dim - 1 ? ", " : "");
                }
                printf("]\n");
            }
        }
    }

    if (h_arr != nullptr)
    {
        free(h_arr);
    }
}

/**
 * @class flatArrToVec
 * @brief converts the memory strip to a vector data structure
 *
 * @param arr pointer to the first memory address
 * @param rows 1
 * @param cols 2
 *
 *
 * @note this is expensive when invoking under each epoch. Its suitable only for a single shot operation
 * Example: when converting flat memory strip to a vector using data loader.
 */
template <typename T>
std::vector<std::vector<T>> Utility::flatArrToVec(const float *arr, int rows, int cols)
{
    std::vector<std::vector<T>> vec2d(rows, std::vector<T>(cols)); // rows and cols allocation

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            vec2d[r][c] = static_cast<T>(arr[r * cols + c]);
        }
    }

    return vec2d;
}

template <typename T>
T *Utility::vectorToFlatStrip(std::vector<T> arr, const std::string& type)
{
    T *newArr = static_cast<T *>(malloc(arr.size() * sizeof(T)));

    // row = 1 and col = n
    for (int col = 0; col < arr.size(); ++col)
    {
        newArr[col] = arr[col];
    }

    if (type == "gpu")
    {
        T *deviceArr;
        cudaMalloc(reinterpret_cast<void**>(&deviceArr),arr.size() * sizeof(T));
        cudaMemcpy(deviceArr, newArr, arr.size() * sizeof(T), cudaMemcpyHostToDevice);

        free(newArr);

        // we will free the cudaMem instead of host memory
        return deviceArr;
    }

    return newArr;
}

/**
 * @class TwoDVectorToFlatMem
 * @brief converts vector data structures to a flat memory strip
 *
 * @param arr pass in vector data structure
 * @param shape prints the shape
 *
 * @warning This is again expensive task to invoke under each epoch. It really hurts the performance very much.
 * Use this in something like a data loader for single shot operation
 */
template <typename T>
T *Utility::TwoDVectorToFlatMem(const std::vector<std::vector<T>> &arr,
                                const bool shape) // This is a bottleneck in the performance I know the fact that we should use flat vector but for the sake of learning I am using this.
{
    if (arr.empty())
        return nullptr;

    const size_t rows = arr.size();
    size_t cols = arr[0].size();

    for (const auto &row : arr)
    {
        if (row.size() != cols)
        {
            throw std::runtime_error(
                "TwoDVectorToFlatMem: jagged vectors are not supported.");
        }
    }

    T *newArr = new T[rows * cols];

    if (shape)
    {
        std::cout << "Shape: ("
                  << rows << ", "
                  << cols << ")\n";
    }

    for (size_t r = 0; r < rows; ++r)
    {
        for (size_t c = 0; c < cols; ++c)
        {
            newArr[r * cols + c] = arr[r][c];
        }
    }

    return newArr;
}

/**
 * @class print2DMatrixLastTwo
 * @brief Prints 4d memory strip's last two matrix.
 *
 * @param arr pass in vector data structure
 * @param batch_size
 * @param n_head
 * @param dim_row
 * @param dim_col
 * @param pointer_type
 *
 * @brief Used for debugging
 */
template <typename T>
void Utility::print2DMatrixLastTwo(
    T *arr,
    const int batch_size,
    const int n_head,
    const int dim_row,
    const int dim_col,
    const std::string& pointer_type)
{

    T *h_arr = static_cast<T *>(malloc(batch_size * n_head * dim_row * dim_col * sizeof(T)));
    if (pointer_type == "device")
    {
        cudaMemcpy(h_arr, arr, batch_size * n_head * dim_row * dim_col * sizeof(T), cudaMemcpyDeviceToHost);
        arr = h_arr;
    }

    for (int b = 0; b < batch_size; b++)
    {
        for (int h = 0; h < n_head; h++)
        {
            printf("%s [%d][%d]\n", "Matrix", b, h);
            for (int row = 0; row < dim_row; row++)
            {
                printf("  [ ");
                for (int col = 0; col < dim_col; col++)
                {
                    int idx = b * (n_head * dim_row * dim_col) + h * (dim_row * dim_col) + row * dim_col + col;
                    printf("%10.4f  ", arr[idx]);
                }
                printf("]\n");
            }
            printf("\n");
        }
    }

    if (pointer_type == "device")
    {
        free(h_arr);
    }
}

/**
 * @class print2DMatrixLastTwoRect
 * @brief Prints 4d memory strip's last two matrix.
 *
 * @param arr pass in vector data structure
 * @param batch_size
 * @param n_head
 * @param seq_len
 * @param head_dim
 * @param label: can pass in anything for label
 * @param pointer_type
 *
 * @brief Used for debugging
 */
template <typename T>
void Utility::print2DMatrixLastTwoRect(
    T *arr,
    const int batch_size,
    const int n_head,
    const int seq_len,
    const int head_dim,
    const char *label,
    const std::string& pointer_type)
{

    T *h_arr = nullptr;
    if (pointer_type == "device")
    {
        h_arr = static_cast<T *>(malloc(batch_size * n_head * seq_len * head_dim * sizeof(T)));
        cudaMemcpy(h_arr, arr, batch_size * n_head * seq_len * head_dim * sizeof(T), cudaMemcpyDeviceToHost);
        arr = h_arr;
    }

    for (int b = 0; b < batch_size; b++)
    {
        for (int h = 0; h < n_head; h++)
        {
            printf("%s [%d][%d]\n", label, b, h);
            for (int row = 0; row < seq_len; row++)
            {
                printf("  [ ");
                for (int col = 0; col < head_dim; col++)
                {
                    int idx = b * (n_head * seq_len * head_dim) + h * (seq_len * head_dim) + row * (head_dim) + col;
                    printf("%10.4f  ", arr[idx]);
                }
                printf("]\n");
            }
            printf("\n");
        }
    }

    if (h_arr != nullptr)
    {
        free(h_arr);
    }
}

/**
 * @class printFlatArray4D
 * @brief Prints the 4d memory strip as if it was a tensor
 *
 * @param data pointer data
 * @param B
 * @param S
 * @param num_heads
 * @param head_dim
 * @param pointer_type
 *
 * @brief Used for debugging
 */
template <typename T>
void Utility::printFlatArray4D(T *data, const int B, const int S, const int num_heads, const int head_dim, const std::string& pointer_type)
{
    float *h_arr = nullptr;

    if (pointer_type == "device")
    {
        h_arr = static_cast<T *>(malloc(B * S * num_heads * head_dim * sizeof(T)));
        cudaMemcpy(h_arr, data, B * S * num_heads * head_dim * sizeof(T), cudaMemcpyDeviceToHost);
        data = h_arr;
    }

    std::cout << "shape: (" << B << ", " << S << ", " << num_heads << ", " << head_dim << ")\n";
    std::cout << "total elements: " << B * S * num_heads * head_dim << "\n\n";

    for (int b = 0; b < B; b++)
        for (int s = 0; s < S; s++)
            for (int h = 0; h < num_heads; h++)
            {
                std::cout << "  [" << b << "][" << s << "][" << h << "] | ";
                for (int d = 0; d < head_dim; d++)
                {
                    int idx = (b * S + s) * (num_heads * head_dim) + h * head_dim + d;
                    std::cout << "[" << idx << "]=" << data[idx] << " ";
                }
                std::cout << "\n";
            }

    if (h_arr != nullptr)
    {
        free(h_arr);
    }
}

/*
    So I cannot make judgement in 4D tensor which is printed as flat.
    Epically for swapNT I want to verify that claim using this method
*/
void Utility::print2DTensorOnDemand(const float *data, int dim0, const int dim1, const int dim2, const int dim3,
                                     const int fix0, const int fix1)
{
    const int base = fix0 * (dim1 * dim2 * dim3) + fix1 * (dim2 * dim3);
    printf("\n[%d][%d][*][*] (%d x %d):\n", fix0, fix1, dim2, dim3);
    for (int i = 0; i < dim2; i++)
    {
        for (int j = 0; j < dim3; j++)
            printf("%8.3f ", data[base + i * dim3 + j]);
        printf("\n");
    }
}

template <typename T>
void Utility::printLastOneOf3D(const T *arr, const int D0, const int D1, const int D2, const std::string& pointer_type)
{
    int i = D0 - 1; // last batch
    int j = D1 - 1; // last row

    float *d_arr = nullptr;

    if (pointer_type == "device")
    {
        d_arr = static_cast<float *>(malloc(D0 * D1 * D2 * sizeof(T)));
        cudaMemcpy(d_arr, arr, D0 * D1 * D2 * sizeof(T), cudaMemcpyDeviceToHost);
        arr = d_arr;
    }

    std::cout << "[";
    for (int k = 0; k < D2; ++k)
    {
        size_t idx = i * D1 * D2 + j * D2 + k;
        std::cout << arr[idx];
        if (k + 1 < D2)
            std::cout << ", ";
    }
    std::cout << "]\n";

    if (pointer_type == "device")
    {
        free(d_arr);
    }
}

template <typename T>
void Utility::printAllOneHot3D(const T *arr, const int D0, const int D1, const int D2)
{
    for (int i = 0; i < D0; ++i)
    {
        for (int j = 0; j < D1; ++j)
        {
            std::cout << "[" << i << "," << j << "]: [";
            for (int k = 0; k < D2; ++k)
            {
                size_t idx = i * D1 * D2 + j * D2 + k;
                std::cout << arr[idx];
                if (k + 1 < D2)
                    std::cout << ", ";
            }
            std::cout << "]\n";
        }
    }
}

// THIS IS FOR PRINTING FLAT ARRAY OUTPUT
// If type is device we allocate temp memory to print
template <typename T>
void Utility::printFlatArray1D(const T *arr, const int N, const string& label, const std::string& pointer_type)
{

    T *d_arr = nullptr;
    if (pointer_type == "device")
    {
        d_arr = static_cast<T *>(malloc(N * sizeof(T)));
        cudaMemcpy(d_arr, arr, N * sizeof(T), cudaMemcpyDeviceToHost);
        arr = d_arr;
    }

    const int max_print = N;
    std::cout << label << " tensor([";
    for (int i = 0; i < N; ++i)
    {
        if (N > max_print && i == max_print / 2)
        {
            std::cout << "..., ";
            i = N - max_print / 2 - 1; // skip to near end
            continue;
        }
        std::cout << std::fixed << std::setprecision(5) << arr[i];
        if (i + 1 < N)
            std::cout << ", ";
    }
    std::cout << "], shape=[" << N << "])\n";

    if (pointer_type == "device")
    {
        free(d_arr);
    }
}

template <typename T>
float Utility::averageFlatStrip2D(const T *arr, const int N)
{

    if (arr == nullptr || N <= 0)
        return 0.0f;

    float sum = 0.0f;

    for (int i = 0; i < N; ++i)
    {
        sum += static_cast<float>(arr[i]);
    }

    return sum / static_cast<float>(N);
}

template <typename T>
void Utility::checkBuf(const char *name, T *d, size_t n)
{
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    size_t nans = 0, infs = 0;
    float mx = 0;
    for (float v : h)
    {
        if (std::isnan(v))
            nans++;
        else if (std::isinf(v))
            infs++;
        else
            mx = std::max(mx, std::fabs(v));
    }

    if (nans > 0 || infs > 0)
    {
        printf("%-22s nan=%zu inf=%zu max|x|=%g\n", name, nans, infs, mx);
    }
}
template <typename T>
void Utility::tensor_min_max(T *tensor, const int N, const std::string& type)
{
    // we could write entire parallel reduction logic here
    // create beautiful data data structures integrate things seamless
    // I see lot of exciting potential but first lets get the end-result right
    T *t = nullptr;
    if (type == "device")
    {
        t = static_cast<T *>(malloc(N * sizeof(T)));
        cudaMemcpy(t, tensor, N * sizeof(T), cudaMemcpyDeviceToHost);
    }
    else
    {
        t = tensor;
    }

    T min = t[0];
    T max = t[0];

    for (int i = 0; i < N; ++i)
    {
        T curr = t[i];
        if (curr > max)
            max = curr;
        if (curr < min)
            min = curr;
    }

    std::cout << "Min: " << min << " Max: " << max << std::endl;
    if (type == "device")
    {
        free(t);
    }
}


// These template definitions live in this translation unit, so instantiate
// the types used by the model and its debug helpers for the linker.
template void Utility::showVector<int>(std::vector<int> &);
template void Utility::showVector<float>(std::vector<float> &);
template void Utility::Print2DVector<int>(const std::vector<std::vector<int>> &, bool);
template void Utility::Print2DVector<float>(const std::vector<std::vector<float>> &, bool);
template void Utility::Print3DVector<int>(const std::vector<std::vector<std::vector<int>>> &, bool);
template void Utility::Print3DVector<float>(const std::vector<std::vector<std::vector<float>>> &, bool);
template void Utility::print_vector<int>(const std::vector<int> &);
template void Utility::print_vector<float>(const std::vector<float> &);

template void Utility::printFlatArray2D<int>(const int*, int, int, const std::string&);
template void Utility::printFlatArray2D<float>(const float*, int, int, const std::string&);

template void Utility::printFlatArray3D<float>(const float *, const int, const int, const int, const bool,const std::string&);
template void Utility::printFlatArray3D<double>(const double *, const int, const int, const int, const bool,const std::string&);

template void Utility::printFlatArray3D<int32_t>(const int32_t *, const int, const int, const int, const bool,const std::string&);
template void Utility::printFlatArray3D<int64_t>(const int64_t *, const int, const int, const int, const bool,const std::string&);

template std::vector<std::vector<int>> Utility::flatArrToVec<int>(const float *, int, int);
template std::vector<std::vector<float>> Utility::flatArrToVec<float>(const float *, int, int);


template int *Utility::vectorToFlatStrip<int>(const std::vector<int>, const std::string&);


template float *Utility::TwoDVectorToFlatMem<float>(const std::vector<std::vector<float>> &, bool);
template void Utility::print2DMatrixLastTwo<float>(float *, const int, const int, const int, const int, const std::string&);
template void Utility::print2DMatrixLastTwoRect<float>(float *, int, int, int, int, const char *, const std::string&);

template void Utility::printFlatArray4D<float>(float *data, int B, int S, int num_heads, int head_dim,const std::string& pointer_type );

template void Utility::printLastOneOf3D<float>(const float *, int, int, int, const std::string&);

template void Utility::printAllOneHot3D<float>(const float *, int, int, int);
template void Utility::printFlatArray1D<float>(const float *, int, const std::string&, const std::string&);
template float Utility::averageFlatStrip2D<float>(const float *, int);
template void Utility::checkBuf<float>(const char *, float *, size_t);
template void Utility::tensor_min_max<float>(float *, int, const std::string&);