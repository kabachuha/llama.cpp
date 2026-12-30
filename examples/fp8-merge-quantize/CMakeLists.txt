set(TARGET llama-fp8-merge-quantize)

add_executable(${TARGET} fp8_lora_quantize.cpp)

# llama-ext.h lives in src/ (staging header for the quantization API)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()