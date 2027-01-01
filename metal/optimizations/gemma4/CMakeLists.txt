cmake_minimum_required(VERSION 3.27)
project(gemma4 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import importlib.metadata as m, pathlib; print(pathlib.Path(m.distribution('mlx').locate_file('mlx/share/cmake/MLX')))"
                OUTPUT_VARIABLE MLX_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)
nanobind_add_module(_gemma4 NB_STATIC NOMINSIZE NB_DOMAIN mlx model.cpp)
target_link_libraries(_gemma4 PRIVATE mlx "-framework IOKit" "-framework CoreFoundation" "-framework Metal" "-framework Foundation")
target_compile_definitions(_gemma4 PRIVATE G4_TURBO=$<BOOL:${G4_TURBO}>)
target_compile_options(_gemma4 PRIVATE -Wall -Wextra -Wno-unused-parameter)
set_target_properties(_gemma4 PROPERTIES BUILD_RPATH "${MLX_LIBRARY_DIRS}")
if(G4_TURBO)
  mlx_build_metallib(TARGET gemma4_gpu TITLE gemma4
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/fusion.metal ${CMAKE_CURRENT_SOURCE_DIR}/attention.metal
    COMPILE_OPTIONS -std=metal4.0 -fno-fast-math "-fmodules-cache-path=${CMAKE_CURRENT_BINARY_DIR}/metal-cache"
    OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_dependencies(_gemma4 gemma4_gpu)
endif()
