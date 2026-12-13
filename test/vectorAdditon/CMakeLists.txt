include(GoogleTest)

if (${PPB_ENABLE_Alpaka})
    add_subdirectory(alpaka)
endif ()
