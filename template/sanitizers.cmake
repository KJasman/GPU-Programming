function(enable_Sanitizers)
    # Give option to enable ASan/UBsan: Default to false
    option(ENABLE_ASAN "Enable ASan" FALSE)
    option(ENABLE_UBSAN "Enable UBsan" FALSE)
    option(ENABLE_TSAN "Enable TSan" FALSE)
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

    message("Sanitizer Enabling Complete.")
endfunction()