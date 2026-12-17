gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES provider.cpp nano.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET gufo_nemochonk)
  get_filename_component(nano_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  target_include_directories(gufo_nemochonk PRIVATE
    "${nano_root}/llama.cpp/ggml/include" "${nano_root}/llama.cpp/include")
  foreach(lib ggml ggml-base llama)
    target_link_libraries(gufo_nemochonk PRIVATE "${nano_root}/hip/bin/lib${lib}.so")
  endforeach()
endif()
