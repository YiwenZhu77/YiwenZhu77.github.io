



if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    npu_op_kernel_options(ascendc_kernels ALL OPTIONS -DASCENDC_DUMP=0 --cce-auto-sync=off)
endif()

npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g -DASCENDC_DUMP=0 --cce-auto-sync=off -I${CMAKE_SOURCE_DIR}/third_party/catlass/include -I$ENV{ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common/ -DCATLASS_ARCH=3510)

npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ./
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
