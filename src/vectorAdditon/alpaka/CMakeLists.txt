add_executable(vec_alpaka VectorAddAlpaka.cpp)
target_link_libraries(vec_alpaka PRIVATE vec_lib alpaka::alpaka)
alpaka_finalize(vec_alpaka)
