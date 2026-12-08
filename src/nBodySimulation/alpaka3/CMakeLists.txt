add_library(nbody_alpaka3_lib STATIC
    Impl_Alpaka3.cpp
    Impl_Alpaka3.h
    Impl_Alpaka3Simd.cpp
    Impl_Alpaka3Simd.h
)
target_link_libraries(nbody_alpaka3_lib PUBLIC nbody_lib)
ppb_alpaka3_finalize(nbody_alpaka3_lib)

add_executable(nbody_alpaka3 main.cpp)
target_link_libraries(nbody_alpaka3 PUBLIC nbody_alpaka3_lib)
ppb_alpaka3_finalize(nbody_alpaka3)
