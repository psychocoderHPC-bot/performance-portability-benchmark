add_library(nbody_alpaka_lib STATIC
    NBodyAlpaka.cpp
    Impl_Alpaka.h
    NBodyAlpakaSimd.cpp
    Impl_AlpakaSimd.h
)
target_link_libraries(nbody_alpaka_lib PUBLIC nbody_lib alpaka::alpaka)
alpaka_finalize(nbody_alpaka_lib)

add_executable(nbody_alpaka NBodyMain.cpp)
target_link_libraries(nbody_alpaka PUBLIC nbody_alpaka_lib alpaka::alpaka)
alpaka_finalize(nbody_alpaka)
