
cmake_minimum_required(VERSION 3.24)
project(character_transformer LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ATTENTION_DEBUG_DUMPS "Enable existing DEBUG tensor dumps and one-epoch run" OFF)
option(ATTENTION_ENGINE_RUN "Enable existing ENGINE_RUN code paths" OFF)

set(ATTENTION_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/src/bin" CACHE PATH
        "Directory for the attention executable")

set_source_files_properties(
        src/main.cpp
        src/include/utils.cpp
        PROPERTIES LANGUAGE CUDA
)

# Shared computational engine sources
set(ENGINE_SOURCES
        src/include/helper.cpp
        src/include/utils.cpp
        src/include/tensor.cpp

        src/kernel/utils.cu

        src/forward/Kernel/layer_norm.cu
        src/forward/Kernel/embedding.cu
        src/forward/Kernel/linear.cu
        src/forward/Kernel/attention_head.cu
        src/forward/Kernel/interface.cu

        src/backpropagation/Kernel/interface_back.cu
        src/backpropagation/Kernel/flash_attention.cu

        src/optimizer/Kernel/AdamW.cu

        "src/GPT_Structure /unordered_map.cpp"
        "src/GPT_Structure /unordered_map.hpp"
        "src/GPT_Structure /autograph.cpp"
        "src/GPT_Structure /autograph.hpp"

        src/optimizer/optimizer_debugger.cpp
        src/optimizer/optimizer_debugger.hpp
        src/optimizer/AdamW.cpp

        src/include/data_loader.cpp

        src/forward/linear.cpp
        src/forward/embeddings.cpp
        src/forward/interface.cpp
        src/forward/layer_norm.cpp
        src/forward/attention_head.cpp

        src/backpropagation/linear_layer_local_and_up.cpp
        src/backpropagation/interface_back.cpp
        src/backpropagation/flash_attention_linear.cpp
        src/backpropagation/flash_attention.cpp
        src/backpropagation/contact_residual_back.cpp
        src/backpropagation/debugger_release.cpp

        # Native bindings
        src/forward/Compute_apis/linear_buildings.cpp
        src/forward/Compute_apis/tensor_building.cpp
        src/forward/Compute_apis/Controllers/tensor_operations.cu
        src/forward/Compute_apis/api_helper.h
        src/forward/Compute_apis/Controlled_apis/foward/linear_api.cpp
        src/forward/Compute_apis/Controlled_apis/foward/linear_api.h
)

# Generate libengine.so
add_library(engine SHARED ${ENGINE_SOURCES})

# Generate the original C++ executable
add_executable(attention src/main.cpp)

# Link the executable to the shared engine
target_link_libraries(attention PRIVATE engine)

# Common compiler configuration
foreach(TARGET_NAME engine attention)

    if(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES)
        target_include_directories(
                ${TARGET_NAME}
                SYSTEM PRIVATE
                ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        )
    endif()

    set_target_properties(${TARGET_NAME} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED YES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
    )

    target_compile_definitions(${TARGET_NAME} PRIVATE
            $<$<BOOL:${ATTENTION_DEBUG_DUMPS}>:DEBUG>
            $<$<BOOL:${ATTENTION_ENGINE_RUN}>:ENGINE_RUN>
    )

endforeach()

# Executable output directory
set_target_properties(attention PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${ATTENTION_OUTPUT_DIRECTORY}"
)

# Shared library output directory
set_target_properties(engine PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${ATTENTION_OUTPUT_DIRECTORY}"
)

# Preserve existing run command
add_custom_target(run
        COMMAND $<TARGET_FILE:attention>
        DEPENDS attention
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        USES_TERMINAL
)
