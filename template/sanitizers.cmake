function(enable_Sanitizers)
    # Give option to enable ASan/UBsan: Default to false
    option(ENABLE_ASAN "Enable ASan" FALSE)
    option(ENABLE_UBSAN "Enable UBsan" FALSE)
    option(ENABLE_TSAN "Enable TSan" FALSE)

    # compute-sanitizer is a separate runtime tool,
    # not a compiler -fsanitize flag -- this just adds the nvcc flags it
    # needs to report accurate line numbers / source correlation.
    option(ENABLE_CUDASAN "Add nvcc flags for NVIDIA compute-sanitizer (-lineinfo)" FALSE)
    message("Enabling sanitizers...")
    # UBsan
    if(ENABLE_UBSAN)
        message("Enabling UBSan..")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined" PARENT_SCOPE)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=undefined" PARENT_SCOPE)
        message("...UBSan Enabled")

    endif()

    # ASan
    if(ENABLE_ASAN)
        message("Enabling ASan...")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address" PARENT_SCOPE)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address" PARENT_SCOPE)
        message("...ASan Enabled")

    # TSan -- Not compatible on ARM chips
    elseif(ENABLE_TSAN)
        message("Enabling TSan...")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=thread" PARENT_SCOPE)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=thread" PARENT_SCOPE)
        message("...TSan Enabled")

    endif()

    # CUDA sanitizer -- orthogonal to the host sanitizers above, since it
    # instruments device code via a separate tool (compute-sanitizer) rather
    # than a compiler -fsanitize flag.
    if(ENABLE_CUDASAN)
        message("Enabling CUDA sanitizer support...")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo" PARENT_SCOPE)
        message("...CUDA sanitizer flags enabled. Run the built binary through, e.g.:")
        message("    compute-sanitizer --tool memcheck ./particle_test")
    endif()

    message("Sanitizer Enabling Complete.")
endfunction()