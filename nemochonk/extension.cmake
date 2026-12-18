# Mistral 5 Nano Preview (NemoChonk Nano 95B-A7B) text generation.

# Host code: params.json, the tekken tokenizer, the v15 chat format, the probe.
gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    src/config.cpp
    src/tekken.cpp
    src/chat_format.cpp
    src/checkpoint.cpp
    src/vision_prep.cpp
    src/probe.cpp
    src/tool_dialect.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    ICU::uc
    ICU::i18n
)

if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>")
  target_compile_options(gufo_nemochonk PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2>)
endif()

# Device weights, kernels and the forward pass.
gufo_extension_target(
  NAME gufo_nemochonk_hip
  SOURCES
    src/engine.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    hip::host
    Threads::Threads
)

if(TARGET gufo_nemochonk_hip)
  gufo_extension_hip_sources(gufo_nemochonk_hip SOURCES src/hip/ops.hip src/hip/vision.hip)
  target_compile_options(gufo_nemochonk_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
endif()

# The text runner and its provider.
gufo_extension_target(
  NAME gufo_nemochonk_text
  SOURCES
    src/continuation.cpp
    src/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_nemochonk_hip
    gufo_nemochonk
    gufo_ext_runtime
    hip::host
)

set(_nemochonk_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _nemochonk_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME nemochonk_format_test
  SOURCES
    tests/format_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    ${_nemochonk_test_libs}
)

gufo_extension_target(
  NAME nemochonk_probe
  SOURCES
    tests/engine_probe.cpp
  LINK_LIBRARIES
    gufo_nemochonk_hip
    gufo_nemochonk
    gufo_ext_runtime
    ${_nemochonk_test_libs}
    hip::host
)

gufo_extension_target(
  NAME nemochonk_gemv_bench
  SOURCES
    tests/gemv_bench.cpp
  LINK_LIBRARIES
    gufo_nemochonk_hip
    gufo_nemochonk
    gufo_ext_runtime
    ${_nemochonk_test_libs}
    hip::host
)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemochonk)
