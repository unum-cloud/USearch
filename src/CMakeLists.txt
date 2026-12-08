# The file runs top to bottom: the classes of every backend - the CPU classes, then one block per GPU vendor - the
# variant libraries, one row per modality, residency and backend, and the dispatch unit over all of them. Every class
# leaves the same three variables, read by the rows: `usearch_class_<class>_kept_`, `usearch_class_<class>_flags_`, the
# ISA flags of a CPU class or the device codes of a GPU class, and `usearch_class_<class>_definitions_`. Every backend
# leaves `usearch_<backend>_classes_`, the classes it declared, and `usearch_<backend>_definitions_`, which its
# libraries compile with.

# The RAM variants compile per CPU class. A variant inlines its class's kits and runs on nothing older, so its unit
# takes the class's instruction set outright and the compiler may use it anywhere inside. A class is its parent plus a
# delta - the kits and the ForkUnion bits `parent_class_of`, `numkong_capabilities_of`, `waiter_for_cpu_class` and
# `atomic_ref_for_cpu_class` add over the parent - restated here row for row. A class inherits its parent's flags, adds
# the flags of each delta kit, and exists only when the parent does and every delta entry is enabled, after any `-D`
# override of its library. A multiversioned build keeps every class that exists. A monoversioned build keeps none, the
# `serial` floor included, and compiles the one `monoversioned` class instead. The kept classes are the rung oracle at
# unit granularity, which the dispatch unit reads as `USEARCH_TARGET_<CLASS>`, 1 or 0, the one gate every variant list
# holds per class, collected in `usearch_cpu_gates_`.
set(usearch_class_serial_exists_ TRUE)
set(usearch_class_serial_kept_ ${USEARCH_MULTIVERSIONED})
set(usearch_class_serial_macro_ SERIAL)
set(usearch_cpu_rows_ serial)
set(usearch_cpu_definitions_ "USEARCH_ARCH_CUDA_=0")

# Unions the kits' flags: x86 `-m<feature>` flags collect, an Arm or RISC-V `-march=` string merges to the newest base
# with every extension once, a Power `-mcpu=` keeps the newest generation, and MSVC's `/arch:` keeps the last, which the
# lineage lists highest.
function (usearch_union_isa_flags out_)
    set(collected_)
    set(arm_base_)
    set(arm_extensions_)
    set(riscv_base_)
    set(riscv_extensions_)
    set(power_generation_)
    set(msvc_arch_)
    foreach (flag_ IN LISTS ARGN)
        if (flag_ MATCHES "^-march=(armv[0-9.]+-a)(.*)$")
            if (NOT arm_base_ OR CMAKE_MATCH_1 STRGREATER arm_base_)
                set(arm_base_ ${CMAKE_MATCH_1})
            endif ()
            string(REPLACE "+" ";" parts_ "${CMAKE_MATCH_2}")
            list(APPEND arm_extensions_ ${parts_})
        elseif (flag_ MATCHES "^-march=(rv[0-9]+[a-z]+)(.*)$")
            if (NOT riscv_base_ OR CMAKE_MATCH_1 STRGREATER riscv_base_)
                set(riscv_base_ ${CMAKE_MATCH_1})
            endif ()
            string(REPLACE "_" ";" parts_ "${CMAKE_MATCH_2}")
            list(APPEND riscv_extensions_ ${parts_})
        elseif (flag_ MATCHES "^-mcpu=power([0-9]+)$")
            if (NOT power_generation_ OR CMAKE_MATCH_1 GREATER power_generation_)
                set(power_generation_ ${CMAKE_MATCH_1})
            endif ()
        elseif (flag_ MATCHES "^/arch:")
            set(msvc_arch_ ${flag_})
        else ()
            list(APPEND collected_ ${flag_})
        endif ()
    endforeach ()
    if (arm_base_)
        list(REMOVE_DUPLICATES arm_extensions_)
        list(JOIN arm_extensions_ "+" joined_)
        list(APPEND collected_ "-march=${arm_base_}+${joined_}")
    endif ()
    if (riscv_base_)
        list(REMOVE_DUPLICATES riscv_extensions_)
        list(JOIN riscv_extensions_ "_" joined_)
        list(APPEND collected_ "-march=${riscv_base_}_${joined_}")
    endif ()
    if (power_generation_)
        list(APPEND collected_ "-mcpu=power${power_generation_}")
    endif ()
    list(APPEND collected_ ${msvc_arch_})
    list(REMOVE_DUPLICATES collected_)
    set(${out_}
        "${collected_}"
        PARENT_SCOPE
    )
endfunction ()

# Declares the CPU class @p class_, gated as `USEARCH_TARGET_<target_macro>`, over the class named after `OVER` and the
# delta entries after it, and records the parent the basic and NVMe rows fall back to.
function (usearch_cpu_class class_ target_macro_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "OVER" "")
    set(exists_ ${usearch_class_${arg_OVER}_exists_})
    set(flags_ ${usearch_class_${arg_OVER}_flags_})
    foreach (entry_ IN LISTS arg_UNPARSED_ARGUMENTS)
        if (numkong_target_${entry_}_compiled)
            list(APPEND flags_ ${numkong_target_${entry_}_flags})
        elseif (NOT forkunion_target_${entry_}_compiled AND NOT usearch_target_${entry_}_compiles_)
            set(exists_ FALSE)
        endif ()
        # StringZilla's kernels of the same generation inlined into the class may need more, like Haswell's `lzcnt`.
        if (stringzilla_target_${entry_}_compiled)
            list(APPEND flags_ ${stringzilla_target_${entry_}_flags})
        endif ()
    endforeach ()
    usearch_union_isa_flags(usearch_class_${class_}_flags_ ${flags_})
    set(usearch_class_${class_}_exists_ ${exists_})
    set(usearch_class_${class_}_kept_ FALSE)
    if (USEARCH_MULTIVERSIONED)
        set(usearch_class_${class_}_kept_ ${exists_})
    endif ()
    set(usearch_class_${class_}_parent_ ${arg_OVER})
    set(usearch_class_${class_}_macro_ ${target_macro_})
    list(APPEND usearch_cpu_rows_ ${class_})
    return(
        PROPAGATE
        usearch_class_${class_}_exists_
        usearch_class_${class_}_kept_
        usearch_class_${class_}_flags_
        usearch_class_${class_}_parent_
        usearch_class_${class_}_macro_
        usearch_cpu_rows_
    )
endfunction ()

# A WebAssembly module holds one SIMD tier, so probe the macros with the same flags its targets use.
if (CMAKE_SYSTEM_NAME STREQUAL "Emscripten" OR CMAKE_SYSTEM_NAME STREQUAL "WASI")
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state()
    foreach (flag_ IN LISTS usearch_target_arch_flags_)
        string(APPEND CMAKE_REQUIRED_FLAGS " ${flag_}")
    endforeach ()
    unset(usearch_target_v128_compiles_ CACHE)
    unset(usearch_target_v128relaxed_compiles_ CACHE)
    check_cxx_source_compiles(
        "#if !defined(__wasm_simd128__)\n#error\n#endif\nint main() { return 0; }" usearch_target_v128_compiles_
    )
    check_cxx_source_compiles(
        "#if !defined(__wasm_relaxed_simd__)\n#error\n#endif\nint main() { return 0; }"
        usearch_target_v128relaxed_compiles_
    )
    cmake_pop_check_state()
endif ()

usearch_cpu_class(intel_haswell INTEL_HASWELL OVER serial haswell)
usearch_cpu_class(
    intel_sierra
    INTEL_SIERRA
    OVER
    intel_haswell
    alder
    sierra
    x86_tpause
    x86_cmpccxadd
)
usearch_cpu_class(intel_skylake INTEL_SKYLAKE OVER intel_haswell skylake)
usearch_cpu_class(intel_icelake INTEL_ICELAKE OVER intel_skylake icelake)
usearch_cpu_class(amd_genoa AMD_GENOA OVER intel_icelake genoa)
usearch_cpu_class(intel_sapphire INTEL_SAPPHIRE OVER amd_genoa sapphire sapphireamx)
usearch_cpu_class(intel_granite INTEL_GRANITE OVER intel_sapphire graniteamx)
usearch_cpu_class(
    intel_diamond
    INTEL_DIAMOND
    OVER
    intel_granite
    alder
    sierra
    diamond
    x86_tpause
    x86_cmpccxadd
)
usearch_cpu_class(aws_g2 AWS_G2 OVER serial neon)
usearch_cpu_class(
    apple_m2
    APPLE_M2
    OVER
    aws_g2
    neonsdot
    neonbfdot
    neonfhm
    arm64_lse
    arm64_rcpc
)
usearch_cpu_class(apple_m4 APPLE_M4 OVER apple_m2 sme smebi32)
usearch_cpu_class(nvidia_vera NVIDIA_VERA OVER apple_m2 neonfp8)
usearch_cpu_class(
    alibaba_c930
    ALIBABA_C930
    OVER
    serial
    rvv
    rvvbb
    riscv64_wrs
    riscv64_zacas
)
usearch_cpu_class(
    ibm_power10
    IBM_POWER10
    OVER
    serial
    powervsx
    powermma
    ppc64_pause
)
usearch_cpu_class(wasm32_v128 WASM32_V128 OVER serial v128)
usearch_cpu_class(wasm64_extended WASM64_EXTENDED OVER wasm32_v128 v128relaxed)

# A monoversioned build compiles one class: every CPU capability its libraries compiled, which is what `USEARCH_MARCH`
# implies plus what a preset vouches for, with the flags of the vouched ones alone, as an Arm `-march` would lower an
# `-mcpu` floor. A GPU capability names its device codes instead.
set(usearch_class_monoversioned_macro_ MONOVERSIONED)
set(usearch_monoversioned_capabilities_)
if (NOT USEARCH_MULTIVERSIONED)
    set(flags_)
    foreach (library_ IN ITEMS numkong stringzilla forkunion)
        get_property(compiled_ GLOBAL PROPERTY ${library_}_capabilities_compiled)
        foreach (capability_ IN LISTS compiled_)
            if (DEFINED ${library_}_target_${capability_}_architectures)
                continue()
            endif ()
            if (NOT ${library_}_target_${capability_}_implied)
                get_property(
                    capability_flags_
                    CACHE ${library_}_target_${capability_}_flags
                    PROPERTY VALUE
                )
                list(APPEND flags_ ${capability_flags_})
            endif ()
            if (NOT "${usearch_monoversioned_capabilities_} " MATCHES " ${capability_} ")
                string(APPEND usearch_monoversioned_capabilities_ " ${capability_}")
            endif ()
        endforeach ()
    endforeach ()
    usearch_union_isa_flags(usearch_class_monoversioned_flags_ ${flags_})
    set(usearch_class_monoversioned_exists_ TRUE)
    set(usearch_class_monoversioned_kept_ TRUE)
endif ()
list(APPEND usearch_cpu_rows_ monoversioned)

# The kept classes, and the monoversioned gate on every CPU unit too, as its unit pairs the libraries' own waiter,
# atomic reference and cache hints.
set(usearch_cpu_classes_)
set(usearch_cpu_gates_)
foreach (class_ IN LISTS usearch_cpu_rows_)
    if (usearch_class_${class_}_kept_)
        list(APPEND usearch_cpu_classes_ ${class_})
        list(APPEND usearch_cpu_gates_ "USEARCH_TARGET_${usearch_class_${class_}_macro_}=1")
    else ()
        list(APPEND usearch_cpu_gates_ "USEARCH_TARGET_${usearch_class_${class_}_macro_}=0")
    endif ()
endforeach ()
set(usearch_monoversioned_definition_ "USEARCH_TARGET_MONOVERSIONED=$<BOOL:${usearch_class_monoversioned_kept_}>")
list(APPEND usearch_cpu_definitions_ ${usearch_monoversioned_definition_})

# Every NVIDIA or AMD unit with kernels compiles twice. Host-only, through Clang's CUDA or HIP mode, it names its
# kernels from device code alone, so nothing registers with or links a GPU runtime, which opens at first use.
# Device-only, NVCC for NVIDIA and Clang for AMD, it compiles into a bundle of the codes the remaining arguments name, a
# CUDA fatbin or a HIP offload bundle, with @p target_'s includes and definitions; the bundle links into @p target_
# page-aligned in a read-only section through an assembler stub, under `<name>_bundle_start` and `<name>_bundle_end`, so
# it travels into archives too. With no codes the bundle is empty, and its devices refuse to load it. NVCC pairs with
# `CMAKE_CUDA_HOST_COMPILER`, splits its optimizations across four threads per architecture while compiling the
# architectures in parallel, and `CMAKE_CUDA_FLAGS` reach its pass, as `CMAKE_CUDA_FLAGS_<CONFIG>` replaces its
# optimization levels. The device pass compiles @p source_, or the `DEVICE` source when the unit keeps its kernels
# apart, as a dense unit does per dtype and an AMD unit must: HIP-Clang refuses a kernel's address in device code, so a
# host function takes it, which the host pass may never compile, or it would emit launch stubs and a fat-binary
# registration. A device pass split across every CPU grew one assembler past 10 GB, so each splits four ways and eight
# run at once. The GPU helpers here serve the tests and benchmarks too, which bundle their own kernels through them.
set_property(GLOBAL APPEND PROPERTY JOB_POOLS usearch_gpu_device_pass=8)
function (usearch_gpu_bundle target_ vendor_ name_ source_)
    cmake_parse_arguments(PARSE_ARGV 4 arg "" "DEVICE" "")
    set(device_source_ ${source_})
    if (arg_DEVICE)
        set(device_source_ ${arg_DEVICE})
    endif ()
    set(bundle_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${target_}/${name_}.bundle)
    # Debug trees compile device code unoptimized, as their host code: NVCC's `-O` reaches only its host compiler, so
    # its debug pass also takes its device compiler and assembler down to `-O0`, without `-G`'s device debug
    # information.
    if (vendor_ STREQUAL "nvidia")
        # NVCC's default leaves Turing and Ampere cubins uncompressed, ten times their compressed size.
        set(device_only_
            "${CUDAToolkit_NVCC_EXECUTABLE};-x;cu;--fatbin;--compress-mode=size;-ccbin;${CMAKE_CUDA_HOST_COMPILER}"
            --expt-relaxed-constexpr -split-compile=4 --threads=0
        )
        separate_arguments(device_flags_ UNIX_COMMAND "${CMAKE_CUDA_FLAGS}")
        # CUDA 13.4's front end cannot lower `__dp4a` at `-O0`, so `cicc` keeps `-O1` even in Debug.
        set(optimization_ "$<$<CONFIG:Debug>:-O0$<SEMICOLON>-Xcicc$<SEMICOLON>-O1$<SEMICOLON>-Xptxas$<SEMICOLON>-O0>"
                          "$<$<NOT:$<CONFIG:Debug>>:-O3>"
        )
        # CUDA is no enabled language here, so a build type's CUDA flags reach this pass only by name.
        if (CMAKE_BUILD_TYPE STREQUAL "Check")
            separate_arguments(optimization_ UNIX_COMMAND "${CMAKE_CUDA_FLAGS_CHECK}")
        elseif (CMAKE_BUILD_TYPE STREQUAL "Develop" OR CMAKE_BUILD_TYPE STREQUAL "Trace")
            separate_arguments(optimization_ UNIX_COMMAND "${CMAKE_CUDA_FLAGS_DEVELOP}")
        elseif (CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" AND DEFINED CMAKE_CUDA_FLAGS_RELWITHDEBINFO)
            separate_arguments(optimization_ UNIX_COMMAND "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
        endif ()
        # The toolkit may be newer than this Clang knows; NVCC compiles the device side, so the check only warns.
        set(host_only_
            "-xcuda;--cuda-host-only;-nocudalib;--cuda-path=${CUDAToolkit_LIBRARY_ROOT};-Wno-unknown-cuda-version"
        )
        # Clang's CUDA mode adds the toolkit's `include` alone, while CUDA 13 keeps `cuda/atomic` in CCCL's own.
        target_include_directories(${target_} SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        set(dependencies_ -MD -MF ${bundle_}.d)
        set(dependencies_only_)
    else ()
        set(device_only_ "${CMAKE_CXX_COMPILER};-x;hip;--cuda-device-only;-c;$<$<BOOL:${USEARCH_WERROR}>:-Werror=pass-failed>")
        set(optimization_ "$<$<CONFIG:Debug>:-O0>" "$<$<NOT:$<CONFIG:Debug>>:-O3>")
        set(host_only_ "-xhip;--cuda-host-only;-nogpulib")
        # ROCm's Clang ignores `-MF` under `--cuda-device-only`, so a preprocessing pass writes the depfile first.
        set(dependencies_)
        set(dependencies_only_ COMMAND ${CMAKE_CXX_COMPILER} -x hip -M -MT ${bundle_} -MF ${bundle_}.d)
    endif ()
    set_source_files_properties(${source_} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "${host_only_}")
    if (arg_UNPARSED_ARGUMENTS)
        set(includes_ "-I$<JOIN:$<TARGET_PROPERTY:${target_},INCLUDE_DIRECTORIES>,$<SEMICOLON>-I>")
        set(definitions_ "-D$<JOIN:$<TARGET_PROPERTY:${target_},COMPILE_DEFINITIONS>,$<SEMICOLON>-D>")
        if (dependencies_only_)
            list(APPEND dependencies_only_ -std=c++23 ${arg_UNPARSED_ARGUMENTS} ${includes_} ${definitions_}
                 ${device_source_}
            )
        endif ()
        add_custom_command(
            OUTPUT ${bundle_}
            ${dependencies_only_}
            COMMAND ${device_only_} -std=c++23 ${optimization_} ${arg_UNPARSED_ARGUMENTS} ${includes_} ${definitions_}
                    ${device_flags_} ${dependencies_} ${device_source_} -o ${bundle_}
            DEPENDS ${device_source_}
            DEPFILE ${bundle_}.d
            COMMENT "Compiling the ${name_} kernels"
            JOB_POOL usearch_gpu_device_pass
            COMMAND_EXPAND_LISTS VERBATIM
        )
    else ()
        file(WRITE ${bundle_} "")
    endif ()
    set(stub_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${target_}/${name_}_bundle.S)
    file(
        WRITE ${stub_}
        ".section .rodata\n.balign 4096\n.globl ${name_}_bundle_start\n${name_}_bundle_start:\n"
        ".incbin \"${bundle_}\"\n.globl ${name_}_bundle_end\n${name_}_bundle_end:\n"
        ".section .note.GNU-stack,\"\",@progbits\n"
    )
    set_source_files_properties(${stub_} PROPERTIES LANGUAGE ASM OBJECT_DEPENDS ${bundle_})
    target_sources(${target_} PRIVATE ${stub_})
endfunction ()

# Puts the host-only flags `usearch_gpu_bundle` gave the GPU unit @p entry_ onto every C++ unit of @p target_, but for
# its assembler stub, so the unit's sibling shards see the vendor's headers and targets as the entry does.
function (usearch_gpu_host_only target_ entry_)
    get_source_file_property(host_only_ ${entry_} COMPILE_OPTIONS)
    foreach (flag_ IN LISTS host_only_)
        target_compile_options(${target_} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${flag_}>")
    endforeach ()
    set_source_files_properties(${entry_} PROPERTIES COMPILE_OPTIONS "")
endfunction ()

# Sets @p output_ to NVCC's codes for CMake-style @p architectures_: a "-real" entry keeps its cubin alone, a "-virtual"
# one its PTX alone, and a bare one both.
function (usearch_cuda_codes output_ architectures_)
    set(codes_)
    foreach (architecture_ IN LISTS architectures_)
        if (architecture_ MATCHES "^([0-9]+[af]?)-real$")
            list(APPEND codes_ --generate-code=arch=compute_${CMAKE_MATCH_1},code=sm_${CMAKE_MATCH_1})
        elseif (architecture_ MATCHES "^([0-9]+[af]?)-virtual$")
            list(APPEND codes_ --generate-code=arch=compute_${CMAKE_MATCH_1},code=compute_${CMAKE_MATCH_1})
        else ()
            list(APPEND codes_ --generate-code=arch=compute_${architecture_},code=sm_${architecture_}
                 --generate-code=arch=compute_${architecture_},code=compute_${architecture_}
            )
        endif ()
    endforeach ()
    set(${output_}
        "${codes_}"
        PARENT_SCOPE
    )
endfunction ()

# Sets @p output_ to the codes of the resolved `USEARCH_CUDA_ARCH` that name any of the codes after it, with or without
# CMake's "-real" or "-virtual", keeping the suffix.
function (usearch_cuda_names output_)
    set(named_)
    foreach (architecture_ IN LISTS usearch_cuda_architectures_)
        if (architecture_ MATCHES "^([0-9]+[af]?)(-real|-virtual)?$")
            if (CMAKE_MATCH_1 IN_LIST ARGN)
                list(APPEND named_ ${architecture_})
            endif ()
        endif ()
    endforeach ()
    set(${output_}
        "${named_}"
        PARENT_SCOPE
    )
endfunction ()

# Sets @p output_ to the `--offload-arch` codes of the processors after it that `USEARCH_ROCM_ARCH` resolves to.
function (usearch_rocm_codes output_)
    set(codes_)
    foreach (processor_ IN LISTS ARGN)
        if (processor_ IN_LIST usearch_rocm_architectures_)
            list(APPEND codes_ --offload-arch=${processor_})
        endif ()
    endforeach ()
    set(${output_}
        "${codes_}"
        PARENT_SCOPE
    )
endfunction ()

# The NVIDIA classes: one per GPU generation, its fatbin compiled for its own codes alone - the device twin of the CPU
# classes' per-unit ISA flags - so no cubin holds another generation's kernels. A class is kept once
# `USEARCH_CUDA_ARCH` resolves to one of its @p selectors_, and compiles the codes that name it: in the release set the
# lowest its kernels need, as PTX where a plain code suffices, otherwise the one named code as SASS. The oldest class is
# the vendor's floor: in a multiversioned build it is always kept and also compiles the forward-compatible PTX it lists,
# which a GPU newer than every class runs. A monoversioned build keeps only the newest class its architecture names,
# which holds every variant. Either build refuses an architecture no class runs. Only a kept class enters the dispatch
# units' ladders, through its gate `USEARCH_TARGET_NVIDIA_<CLASS>` in `usearch_gpu_gates_`, 1 or 0. NVCC is only a
# device compiler here; the dispatch unit sees `USEARCH_ARCH_CUDA_` either way.
set(usearch_gpu_gates_)
if (USEARCH_CUDA_ARCH)
    set(usearch_nvidia_classes_)
    set(usearch_nvidia_architectures_)
    set(usearch_nvidia_kept_)
    set(usearch_nvidia_definitions_ "USEARCH_ARCH_CUDA_=1" ${usearch_monoversioned_definition_})
    function (usearch_nvidia_class class_ target_macro_)
        usearch_cuda_names(named_ ${ARGN})
        set(architectures_ ${named_})
        if (USEARCH_MULTIVERSIONED)
            foreach (selector_ IN LISTS ARGN)
                if (selector_ MATCHES "-virtual$" AND NOT selector_ IN_LIST architectures_)
                    list(APPEND architectures_ ${selector_})
                endif ()
            endforeach ()
        endif ()
        set(kept_ FALSE)
        if (architectures_)
            set(kept_ TRUE)
        endif ()
        if (named_ AND NOT USEARCH_MULTIVERSIONED)
            foreach (older_ IN LISTS usearch_nvidia_classes_)
                set(usearch_class_${older_}_kept_
                    FALSE
                    PARENT_SCOPE
                )
            endforeach ()
            set(usearch_nvidia_kept_
                ${class_}
                PARENT_SCOPE
            )
        endif ()
        usearch_cuda_codes(codes_ "${architectures_}")
        set(usearch_class_${class_}_kept_
            ${kept_}
            PARENT_SCOPE
        )
        set(usearch_class_${class_}_macro_
            NVIDIA_${target_macro_}
            PARENT_SCOPE
        )
        set(usearch_class_${class_}_flags_
            "${codes_}"
            PARENT_SCOPE
        )
        set(usearch_nvidia_classes_
            ${usearch_nvidia_classes_} ${class_}
            PARENT_SCOPE
        )
        set(usearch_nvidia_architectures_
            ${usearch_nvidia_architectures_} ${named_}
            PARENT_SCOPE
        )
    endfunction ()
    usearch_nvidia_class(nvidia_ampere AMPERE 80 86 80-virtual)
    usearch_nvidia_class(nvidia_ada ADA 89)
    usearch_nvidia_class(nvidia_hopper HOPPER 90 90a)
    usearch_nvidia_class(
        nvidia_blackwell
        BLACKWELL
        100
        100a
        100f
        103a
        103f
    )
    usearch_nvidia_class(nvidia_blackwellrtx BLACKWELLRTX 120 120f 121 121f)
    foreach (architecture_ IN LISTS usearch_cuda_architectures_)
        if (NOT architecture_ IN_LIST usearch_nvidia_architectures_)
            message(FATAL_ERROR "USearch: no GPU class runs ${architecture_}; name an architecture a class claims")
        endif ()
    endforeach ()
else ()
    set(usearch_nvidia_definitions_ "USEARCH_ARCH_CUDA_=0")
    list(
        APPEND
        usearch_gpu_gates_
        USEARCH_TARGET_NVIDIA_AMPERE=0
        USEARCH_TARGET_NVIDIA_ADA=0
        USEARCH_TARGET_NVIDIA_HOPPER=0
        USEARCH_TARGET_NVIDIA_BLACKWELL=0
        USEARCH_TARGET_NVIDIA_BLACKWELLRTX=0
    )
endif ()

# The AMD classes, each embedding a code object for each of its processors `USEARCH_ROCM_ARCH` resolves to, through
# ROCm's Clang, never through CMake's HIP language, whose fat binaries would register with `libamdhip64`. A class none
# of whose processors is resolved is not kept, a monoversioned build keeps only the newest class its processor names,
# and only a kept one enters the dispatch units' ladders through `USEARCH_TARGET_AMD_<CLASS>`. AMD has no
# forward-compatible code, so CDNA3 is the floor, and a build refuses a processor no class runs.
if (USEARCH_ROCM_ARCH)
    set(usearch_amd_classes_)
    set(usearch_amd_architectures_)
    set(usearch_amd_definitions_ "USEARCH_ARCH_ROCM_=1" ${usearch_monoversioned_definition_})
    function (usearch_amd_class class_ target_macro_)
        set(processors_)
        foreach (processor_ IN LISTS ARGN)
            if (processor_ IN_LIST usearch_rocm_architectures_)
                list(APPEND processors_ ${processor_})
            endif ()
        endforeach ()
        usearch_rocm_codes(codes_ ${processors_})
        set(named_ FALSE)
        if (codes_)
            set(named_ TRUE)
        endif ()
        if (named_ AND NOT USEARCH_MULTIVERSIONED)
            foreach (older_ IN LISTS usearch_amd_classes_)
                set(usearch_class_${older_}_kept_
                    FALSE
                    PARENT_SCOPE
                )
            endforeach ()
        endif ()
        set(usearch_class_${class_}_kept_
            ${named_}
            PARENT_SCOPE
        )
        set(usearch_class_${class_}_macro_
            AMD_${target_macro_}
            PARENT_SCOPE
        )
        set(usearch_class_${class_}_flags_
            "${codes_}"
            PARENT_SCOPE
        )
        set(usearch_amd_classes_
            ${usearch_amd_classes_} ${class_}
            PARENT_SCOPE
        )
        set(usearch_amd_architectures_
            ${usearch_amd_architectures_} ${processors_}
            PARENT_SCOPE
        )
    endfunction ()
    usearch_amd_class(amd_cdna3 CDNA3 gfx942 gfx950)
    usearch_amd_class(amd_cdna4 CDNA4 gfx950)
    usearch_amd_class(amd_cdna5 CDNA5 gfx1250 gfx1251)
    foreach (architecture_ IN LISTS usearch_rocm_architectures_)
        if (NOT architecture_ IN_LIST usearch_amd_architectures_)
            message(FATAL_ERROR "USearch: no GPU class runs ${architecture_}; name an architecture a class claims")
        endif ()
    endforeach ()
else ()
    list(APPEND usearch_gpu_gates_ USEARCH_TARGET_AMD_CDNA3=0 USEARCH_TARGET_AMD_CDNA4=0 USEARCH_TARGET_AMD_CDNA5=0)
endif ()

# The Apple classes, one per Metal generation, whose kernels compile from embedded source at first use, one library per
# dtype and class, so no Metal toolchain is needed to build them and a class holds no flags. A class is kept for `all`
# or its own @p family_, and a monoversioned build keeps only the newest. Nothing links Metal, Foundation or `libobjc`,
# which `metal_api` opens at first use.
if (USEARCH_METAL_ARCH)
    set(usearch_apple_classes_)
    set(usearch_apple_definitions_ "USEARCH_ARCH_METAL_=1" ${usearch_monoversioned_definition_})
    function (usearch_apple_class class_ target_macro_ family_)
        set(named_ FALSE)
        if (USEARCH_METAL_ARCH STREQUAL "all" OR USEARCH_METAL_ARCH STREQUAL family_)
            set(named_ TRUE)
        endif ()
        if (named_ AND NOT USEARCH_MULTIVERSIONED)
            foreach (older_ IN LISTS usearch_apple_classes_)
                set(usearch_class_${older_}_kept_
                    FALSE
                    PARENT_SCOPE
                )
            endforeach ()
        endif ()
        set(usearch_class_${class_}_kept_
            ${named_}
            PARENT_SCOPE
        )
        set(usearch_class_${class_}_macro_
            APPLE_${target_macro_}
            PARENT_SCOPE
        )
        set(usearch_apple_classes_
            ${usearch_apple_classes_} ${class_}
            PARENT_SCOPE
        )
    endfunction ()
    usearch_apple_class(apple_metal7 METAL7 apple7)
    usearch_apple_class(apple_metal9 METAL9 apple9)
    usearch_apple_class(apple_metal10 METAL10 apple10)
else ()
    list(APPEND usearch_gpu_gates_ USEARCH_TARGET_APPLE_METAL7=0 USEARCH_TARGET_APPLE_METAL9=0
         USEARCH_TARGET_APPLE_METAL10=0
    )
endif ()

# The gates of every declared GPU class, 1 for a kept one.
set(usearch_gpu_kept_)
foreach (class_ IN LISTS usearch_nvidia_classes_ usearch_amd_classes_ usearch_apple_classes_)
    if (usearch_class_${class_}_kept_)
        list(APPEND usearch_gpu_gates_ "USEARCH_TARGET_${usearch_class_${class_}_macro_}=1")
        string(APPEND usearch_gpu_kept_ ", ${class_}")
    else ()
        list(APPEND usearch_gpu_gates_ "USEARCH_TARGET_${usearch_class_${class_}_macro_}=0")
    endif ()
endforeach ()

# An NVIDIA or AMD class unit learns its class from its own `USEARCH_TARGET_<VENDOR>_<CLASS>`, 1 for itself and 0 for
# its vendor's other classes, and defines no NumKong or StringZilla kernel: their GPU floors are off, while the building
# blocks of every generation stay open wherever the vendor compiles, so a class bundle holds USearch's kernels alone.
foreach (vendor_ IN ITEMS nvidia amd)
    if (vendor_ STREQUAL "nvidia")
        set(floors_ "NUMKONG_TARGET_CUDA=0" "STRINGZILLA_TARGET_CUDA=0")
    else ()
        set(floors_ "NUMKONG_TARGET_ROCM=0" "STRINGZILLA_TARGET_ROCM=0")
    endif ()
    foreach (class_ IN LISTS usearch_${vendor_}_classes_)
        set(usearch_class_${class_}_definitions_ ${floors_})
        foreach (sibling_ IN LISTS usearch_${vendor_}_classes_)
            set(own_ 0)
            if (sibling_ STREQUAL class_)
                set(own_ 1)
            endif ()
            list(APPEND usearch_class_${class_}_definitions_
                 "USEARCH_TARGET_${usearch_class_${sibling_}_macro_}=${own_}"
            )
        endforeach ()
    endforeach ()
endforeach ()

if (USEARCH_MARCH)
    set(usearch_floor_ "${USEARCH_MARCH}")
else ()
    set(usearch_floor_ "the portable floor")
endif ()
if (USEARCH_MULTIVERSIONED)
    message(STATUS "USearch: multiversioned above ${usearch_floor_}")
else ()
    message(
        STATUS "USearch: monoversioned for ${usearch_floor_}:${usearch_monoversioned_capabilities_}${usearch_gpu_kept_}"
    )
endif ()

# Declares the object library @p target_ of the units after `SOURCES`, wired as every library here is: the shared setup,
# this directory's includes, yyjson and ForkUnion, and the `DEFINITIONS` and `LIBRARIES` it adds.
function (usearch_object_library target_)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;DEFINITIONS;LIBRARIES")
    add_library(${target_} OBJECT ${arg_SOURCES})
    usearch_setup_target(${target_})
    # A shared library or Python module built of these objects exports only the `USEARCH_EXPORT` entry points, which
    # `USEARCH_EXPORTING` turns from imports into exports on Windows.
    set_target_properties(
        ${target_}
        PROPERTIES C_VISIBILITY_PRESET hidden
                   CXX_VISIBILITY_PRESET hidden
                   VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(${target_} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(${target_} PRIVATE USEARCH_EXPORTING=1 ${arg_DEFINITIONS})
    target_link_libraries(${target_} PRIVATE yyjson forkunion::cpp ${arg_LIBRARIES})
endfunction ()

# Declares the @p modality_ variants resident in @p residency_ on @p backend_, over the classes after it that are kept,
# and adds the libraries to `usearch_<backend>_variants_`. Each class's unit is
# `<modality>/<residency>_variants_<class>`, but for a GPU class of a modality with a vendor's unit
# `<modality>/<residency>_variants_<backend>`: that unit serves the classes without a unit of their own, and the one
# class of a monoversioned build, reading its class off the class's own target and finding its bundles in that class's
# table. A CPU or Apple backend builds one library, `usearch_<modality>_<residency>_variants`, with `_apple` for Apple,
# of a unit per class compiled with its class's flags. An NVIDIA or AMD backend builds one library per class,
# `usearch_<modality>_<residency>_variants_<class>`, since each bundles its own device codes under its own class target,
# and links the dynamic loader its runtime opens through. A modality naming its `KERNELS`, the dtypes or metrics its
# kernels specialize on, keeps the host variants in the class unit, `.cpp` on NVIDIA and `.hip` on AMD, and compiles
# each from `<modality>/<residency>_kernels_<backend>_<kernel>` into a bundle of its own, once per class, in the order
# of its member table, which a selection filters before the call; the others compile their one class unit both ways,
# `.cu` on NVIDIA and `.hip` on AMD, whose unit splits its passes on `__HIP_DEVICE_COMPILE__`. A modality whose
# selection keeps nothing skips its rows. A row naming its `GATE` tells its dispatch unit `<modality>_index.cpp` which
# listed classes it compiled, as `USEARCH_TARGET_<GATE>_<CLASS>`, 1 or 0: on a CPU since an ancestor it compiles for a
# kept class may be no kept class itself, and on a GPU since a class the hardware ladder keeps may hold no row of the
# modality.
function (usearch_variants modality_ residency_ backend_)
    cmake_parse_arguments(PARSE_ARGV 3 arg "" "GATE" "DEFINITIONS;LIBRARIES;KERNELS")
    set(library_ usearch_${modality_}_${residency_}_variants)
    set(unit_ ${modality_}/${residency_}_variants)
    set(classes_)
    if (backend_ STREQUAL "cpu")
        # Each kept CPU class compiles as itself where the row lists it, else as the nearest ancestor the row lists.
        foreach (kept_ IN LISTS usearch_cpu_classes_)
            set(ancestor_ ${kept_})
            while (ancestor_ AND NOT ancestor_ IN_LIST arg_UNPARSED_ARGUMENTS)
                set(ancestor_ ${usearch_class_${ancestor_}_parent_})
            endwhile ()
            if (ancestor_ AND NOT ancestor_ IN_LIST classes_)
                list(APPEND classes_ ${ancestor_})
            endif ()
        endforeach ()
        if (arg_GATE)
            set(gates_)
            foreach (class_ IN LISTS arg_UNPARSED_ARGUMENTS)
                if (class_ IN_LIST classes_)
                    list(APPEND gates_ "USEARCH_TARGET_${arg_GATE}_${usearch_class_${class_}_macro_}=1")
                else ()
                    list(APPEND gates_ "USEARCH_TARGET_${arg_GATE}_${usearch_class_${class_}_macro_}=0")
                endif ()
            endforeach ()
            set_property(
                SOURCE ${modality_}_index.cpp
                APPEND
                PROPERTY COMPILE_DEFINITIONS ${gates_}
            )
        endif ()
    else ()
        set(gates_)
        foreach (class_ IN LISTS arg_UNPARSED_ARGUMENTS)
            if (usearch_class_${class_}_kept_)
                list(APPEND classes_ ${class_})
                list(APPEND gates_ "USEARCH_TARGET_${arg_GATE}_${usearch_class_${class_}_macro_}=1")
            else ()
                list(APPEND gates_ "USEARCH_TARGET_${arg_GATE}_${usearch_class_${class_}_macro_}=0")
            endif ()
        endforeach ()
        if (arg_GATE)
            set_property(
                SOURCE ${modality_}_index.cpp
                APPEND
                PROPERTY COMPILE_DEFINITIONS ${gates_}
            )
        endif ()
    endif ()
    if (NOT classes_)
        return()
    endif ()
    set(libraries_)
    if (backend_ STREQUAL "cpu" OR backend_ STREQUAL "apple")
        if (backend_ STREQUAL "apple")
            set(library_ ${library_}_apple)
        endif ()
        usearch_object_library(
            ${library_}
            DEFINITIONS ${usearch_${backend_}_definitions_} ${arg_DEFINITIONS}
            LIBRARIES ${arg_LIBRARIES}
        )
        foreach (class_ IN LISTS classes_)
            target_sources(${library_} PRIVATE ${unit_}_${class_}.cpp)
        endforeach ()
        list(APPEND libraries_ ${library_})
    else ()
        foreach (class_ IN LISTS classes_)
            set(target_ ${library_}_${class_})
            if (NOT arg_KERNELS AND backend_ STREQUAL "nvidia")
                set(unit_extension_ cu)
            elseif (NOT arg_KERNELS)
                set(unit_extension_ hip)
            elseif (backend_ STREQUAL "nvidia")
                set(unit_extension_ cpp)
                set(extension_ cu)
            else ()
                set(unit_extension_ hip)
                set(extension_ hip)
            endif ()
            set(unit_suffix_ ${class_})
            if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${unit_}_${backend_}.${unit_extension_}
                AND (NOT USEARCH_MULTIVERSIONED OR NOT EXISTS
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/${unit_}_${class_}.${unit_extension_})
            )
                set(unit_suffix_ ${backend_})
            endif ()
            set(source_ ${CMAKE_CURRENT_SOURCE_DIR}/${unit_}_${unit_suffix_}.${unit_extension_})
            usearch_object_library(
                ${target_}
                SOURCES ${source_}
                DEFINITIONS ${usearch_${backend_}_definitions_} ${usearch_class_${class_}_definitions_}
                            ${arg_DEFINITIONS}
                LIBRARIES ${arg_LIBRARIES}
            )
            target_link_libraries(${target_} PUBLIC ${CMAKE_DL_LIBS})
            set(rows_)
            if (NOT arg_KERNELS)
                usearch_gpu_bundle(
                    ${target_} ${backend_} ${modality_}_${class_} ${source_} ${usearch_class_${class_}_flags_}
                )
                set(rows_ ".quad ${modality_}_${class_}_bundle_start, ${modality_}_${class_}_bundle_end\n")
            endif ()
            foreach (kernel_ IN LISTS arg_KERNELS)
                usearch_gpu_bundle(
                    ${target_}
                    ${backend_}
                    ${modality_}_${class_}_${kernel_}
                    ${source_}
                    ${usearch_class_${class_}_flags_}
                    DEVICE
                    ${CMAKE_CURRENT_SOURCE_DIR}/${modality_}/${residency_}_kernels_${backend_}_${kernel_}.${extension_}
                )
                string(
                    APPEND
                    rows_
                    ".quad ${modality_}_${class_}_${kernel_}_bundle_start, ${modality_}_${class_}_${kernel_}_bundle_end\n"
                )
            endforeach ()
            # The class unit finds each bundle in one table of two addresses per bundle, in `KERNELS` order, under
            # `<modality>_<class>_bundles`.
            set(table_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${target_}/${modality_}_${class_}_bundles.S)
            file(WRITE ${table_} ".section .data.rel.ro\n.balign 8\n.globl ${modality_}_${class_}_bundles\n"
                                 "${modality_}_${class_}_bundles:\n${rows_}.section .note.GNU-stack,\"\",@progbits\n"
            )
            set_source_files_properties(${table_} PROPERTIES LANGUAGE ASM)
            target_sources(${target_} PRIVATE ${table_})
            list(APPEND libraries_ ${target_})
        endforeach ()
    endif ()
    set(usearch_${backend_}_variants_
        ${usearch_${backend_}_variants_} ${libraries_}
        PARENT_SCOPE
    )
endfunction ()

# The dense NVMe variants compile for the CPU classes whose 4-way or tiles kits a storage walk or scan tells apart: they
# carry no waiter or atomic reference, so alibaba_c930, which advances only by those, takes none, and a WebAssembly
# module reads no storage directly. The sequence, shapes and geospatial variants compile for the CPU classes where any
# of their StringZilla or NumKong kits advance, and a modality whose kits stay put at a class falls back down its kit
# chain; on NVIDIA they need nothing past the Ampere floor, so a multiversioned build compiles them for the Ampere
# class, shapes adding datacenter Blackwell for its packed f16 kit, and a monoversioned build for its one kept class.
set(usearch_dense_nvme_classes_
    serial
    intel_haswell
    intel_sierra
    intel_skylake
    intel_icelake
    amd_genoa
    intel_sapphire
    intel_granite
    intel_diamond
    aws_g2
    apple_m2
    apple_m4
    nvidia_vera
    ibm_power10
)
set(usearch_basic_cpu_classes_
    serial
    intel_haswell
    intel_skylake
    aws_g2
    apple_m2
    alibaba_c930
    ibm_power10
    wasm64_extended
)
if (NOT USEARCH_MULTIVERSIONED)
    set(usearch_dense_nvme_classes_ monoversioned)
    set(usearch_basic_cpu_classes_ monoversioned)
endif ()

# The variant libraries: one row per modality, residency and backend. A backend a modality lacks is a missing row, and a
# row over the classes of a vendor this tree does not build declares nothing.
set(usearch_cpu_variants_)
set(usearch_nvidia_variants_)
set(usearch_amd_variants_)
set(usearch_apple_variants_)

# Every kept NVIDIA and AMD class bundles one empty kernel for its own codes, `usearch_<class>_probe`, which the device
# listing asks each driver to load, so discovery reads no modality's bundles and holds whatever the selections keep.
foreach (vendor_ IN ITEMS nvidia amd)
    if (vendor_ STREQUAL "nvidia")
        set(extension_ cu)
    else ()
        set(extension_ hip)
    endif ()
    foreach (class_ IN LISTS usearch_${vendor_}_classes_)
        if (usearch_class_${class_}_kept_)
            set(target_ usearch_${class_}_probe)
            usearch_object_library(
                ${target_} DEFINITIONS ${usearch_${vendor_}_definitions_} ${usearch_class_${class_}_definitions_}
            )
            usearch_gpu_bundle(
                ${target_} ${vendor_} ${target_} ${CMAKE_CURRENT_SOURCE_DIR}/probe_kernels_${vendor_}.${extension_}
                ${usearch_class_${class_}_flags_}
            )
            set(table_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${target_}/${target_}.S)
            file(WRITE ${table_} ".section .data.rel.ro\n.balign 8\n.globl ${target_}\n${target_}:\n"
                                 ".quad ${target_}_bundle_start, ${target_}_bundle_end\n"
                                 ".section .note.GNU-stack,\"\",@progbits\n"
            )
            set_source_files_properties(${table_} PROPERTIES LANGUAGE ASM)
            target_sources(${target_} PRIVATE ${table_})
            list(APPEND usearch_${vendor_}_variants_ ${target_})
        endif ()
    endforeach ()
endforeach ()

usearch_variants(dense ram cpu ${usearch_cpu_classes_})
usearch_variants(dense nvme cpu ${usearch_dense_nvme_classes_} GATE NVME)
if (usearch_DENSE_DTYPES_kept_)
    usearch_variants(dense vram nvidia ${usearch_nvidia_classes_} GATE DENSE KERNELS ${usearch_DENSE_DTYPES_bundles_})
    usearch_variants(dense vram amd ${usearch_amd_classes_} GATE DENSE KERNELS ${usearch_DENSE_DTYPES_bundles_})
    usearch_variants(dense vram apple ${usearch_apple_classes_} GATE DENSE)
endif ()
if (usearch_SEQUENCE_METRICS_kept_)
    usearch_variants(
        sequence cpu cpu ${usearch_basic_cpu_classes_} GATE BASIC
        DEFINITIONS "STRINGZILLA_HEADER_ONLY=1"
        LIBRARIES stringzilla::header
    )
endif ()
if (usearch_SHAPES_METRICS_kept_ AND usearch_SHAPES_DTYPES_kept_)
    usearch_variants(shapes cpu cpu ${usearch_basic_cpu_classes_} GATE BASIC LIBRARIES stringzilla::header)
endif ()
if (usearch_GEOSPATIAL_RELATIONS_kept_)
    usearch_variants(geospatial cpu cpu ${usearch_basic_cpu_classes_} GATE BASIC LIBRARIES stringzilla::header)
endif ()
# The GPU rows of sequence and shapes compile the kernel units of the families their selections keep; a shapes family
# without device units, as the ordered ones have yet, keeps no shapes row.
if (USEARCH_MULTIVERSIONED)
    set(usearch_basic_nvidia_classes_ nvidia_ampere)
    set(usearch_shapes_nvidia_f16_classes_ nvidia_blackwell)
else ()
    set(usearch_basic_nvidia_classes_ ${usearch_nvidia_kept_})
    set(usearch_shapes_nvidia_f16_classes_)
endif ()
if (usearch_SEQUENCE_METRICS_kept_)
    usearch_variants(
        sequence vram nvidia ${usearch_basic_nvidia_classes_} GATE BASIC
        KERNELS ${usearch_SEQUENCE_METRICS_bundles_}
        DEFINITIONS "STRINGZILLA_HEADER_ONLY=1"
        LIBRARIES stringzilla::header
    )
endif ()
# A width `USEARCH_SHAPES_DTYPES` leaves out compiles no bundle, so a class table holds each kept family's kept widths
# alone, f16 before f32, where the class units find them by `shapes_dtype_compiled`. Multiversioned Blackwell's packed
# f16 kits walk the nearest family alone, so its row compiles those units alone.
set(usearch_shapes_bundles_)
set(usearch_shapes_nearest_bundles_)
set(usearch_shapes_nearest_f16_bundles_)
foreach (family_ IN LISTS usearch_SHAPES_METRICS_families_)
    foreach (width_ IN LISTS usearch_SHAPES_DTYPES_kept_)
        foreach (unit_ IN LISTS usearch_SHAPES_METRICS_${family_}_${width_}_bundles_)
            if (NOT unit_ IN_LIST usearch_SHAPES_METRICS_bundles_)
                continue()
            endif ()
            list(APPEND usearch_shapes_bundles_ ${unit_})
            if (family_ STREQUAL "nearest")
                list(APPEND usearch_shapes_nearest_bundles_ ${unit_})
            endif ()
            if (family_ STREQUAL "nearest" AND width_ STREQUAL "f16")
                list(APPEND usearch_shapes_nearest_f16_bundles_ ${unit_})
            endif ()
        endforeach ()
    endforeach ()
endforeach ()
if (usearch_shapes_bundles_)
    usearch_variants(
        shapes vram nvidia ${usearch_basic_nvidia_classes_} GATE BASIC
        KERNELS ${usearch_shapes_bundles_}
    )
endif ()
if (usearch_shapes_nearest_f16_bundles_ AND usearch_shapes_nvidia_f16_classes_)
    usearch_variants(
        shapes vram nvidia ${usearch_shapes_nvidia_f16_classes_} GATE BASIC
        KERNELS ${usearch_shapes_nearest_f16_bundles_}
    )
endif ()
if (usearch_GEOSPATIAL_RELATIONS_kept_)
    usearch_variants(geospatial vram nvidia ${usearch_basic_nvidia_classes_} GATE BASIC)
endif ()
usearch_variants(basic vram nvidia ${usearch_basic_nvidia_classes_})
# On AMD every class bundles its own kernels over its own wavefront, 64 lanes on CDNA3 and CDNA4 and 32 on CDNA5, so
# every kept class compiles every modality, multiversioned or not.
if (usearch_SEQUENCE_METRICS_kept_)
    usearch_variants(
        sequence vram amd ${usearch_amd_classes_} GATE BASIC
        KERNELS ${usearch_SEQUENCE_METRICS_bundles_}
        DEFINITIONS "STRINGZILLA_HEADER_ONLY=1"
        LIBRARIES stringzilla::header
    )
endif ()
if (usearch_shapes_bundles_)
    usearch_variants(
        shapes vram amd ${usearch_amd_classes_} GATE BASIC
        KERNELS ${usearch_shapes_bundles_}
    )
endif ()
if (usearch_GEOSPATIAL_RELATIONS_kept_)
    usearch_variants(geospatial vram amd ${usearch_amd_classes_} GATE BASIC)
endif ()
usearch_variants(basic vram amd ${usearch_amd_classes_})
# On Apple GPUs the sequence and f16 shapes kits need nothing past the Apple7 floor, so both compile for it alone, and a
# monoversioned build keeping a newer Apple class holds none; geospatial and f32 shapes have no Apple kernel meeting
# their numerics contract. Every kept shapes family walks there, each compiling its own library at its first use. The
# units splice StringZilla's and NumKong's Metal sources, which those headers embed by their include paths.
if (usearch_SEQUENCE_METRICS_kept_)
    usearch_variants(
        sequence vram apple apple_metal7 GATE BASIC
        DEFINITIONS "STRINGZILLA_HEADER_ONLY=1" "STRINGZILLA_ARCH_METAL_=1"
        LIBRARIES stringzilla::header
    )
endif ()
if (usearch_SHAPES_METRICS_bundles_ AND "f16" IN_LIST usearch_SHAPES_DTYPES_kept_)
    usearch_variants(
        shapes vram apple apple_metal7 GATE BASIC
        DEFINITIONS "NUMKONG_ARCH_METAL_=1"
        LIBRARIES stringzilla::header
    )
endif ()
foreach (modality_ IN ITEMS sequence shapes)
    if (TARGET usearch_${modality_}_vram_variants_apple)
        target_compile_options(
            usearch_${modality_}_vram_variants_apple PRIVATE "--embed-dir=${stringzilla_SOURCE_DIR}/include"
                                                             "--embed-dir=${numkong_SOURCE_DIR}/include"
        )
    endif ()
endforeach ()

# The type-erased implementations behind the C interface: the dispatch units visit the variants through their explicitly
# instantiated views and compile at the baseline, since they inline no kernel, gated per CPU and GPU class and told
# which GPU vendors entered.
usearch_object_library(
    usearch_punned
    SOURCES types.cpp arrow.cpp dense_index.cpp sequence_index.cpp shapes_index.cpp geospatial_index.cpp
    DEFINITIONS ${usearch_cpu_gates_} ${usearch_gpu_gates_} ${usearch_nvidia_definitions_} ${usearch_amd_definitions_}
                ${usearch_apple_definitions_}
    LIBRARIES stringzilla::header
)
# The GPU drivers open at first use, and glibc before 2.34 keeps `dlopen` in libdl.
target_link_libraries(usearch_punned PUBLIC ${CMAKE_DL_LIBS})
# `usearch_version_name` answers VERSION whole, a candidate's suffix included; the C macros keep its numbers.
set_source_files_properties(
    types.cpp PROPERTIES COMPILE_DEFINITIONS "USEARCH_VERSION_NAME=\"${usearch_version_name_}\""
)

# Objects never travel through another object library, so every consumer names the whole set: executables and shared
# libraries link the targets and inherit their dependencies, an archive takes the objects themselves.
set(USEARCH_PUNNED_LIBRARIES usearch_punned ${usearch_cpu_variants_} ${usearch_nvidia_variants_}
                             ${usearch_amd_variants_} ${usearch_apple_variants_}
)
set(USEARCH_PUNNED_OBJECTS)
foreach (library_ IN LISTS USEARCH_PUNNED_LIBRARIES)
    list(APPEND USEARCH_PUNNED_OBJECTS $<TARGET_OBJECTS:${library_}>)
endforeach ()

# This article discusses a better way to allow building either static or shared libraries:
# https://alexreinking.com/blog/building-a-dual-shared-and-static-library-with-cmake.html
#
# Both flavors are the punned objects under another name. The shared one links the object libraries and inherits their
# dependencies; the archive takes the objects themselves, since an archive links nothing - and linking a library instead
# would drop every symbol nothing inside referenced, which is the entire C interface.
#
# For the same reason the archive holds its dependencies' objects: one leaving yyjson or ForkUnion undefined makes every
# consumer hunt more archives out of the dependency tree to link one of ours. NumKong's kernels are inlined, so its
# library holds nothing the archive needs.
#
# Each flavor joins an export set, which the root's install lists name, so `find_package(usearch)` names them
# `usearch::shared` and `usearch::static`.
add_library(usearch_static STATIC ${USEARCH_PUNNED_OBJECTS} $<TARGET_OBJECTS:yyjson> $<TARGET_OBJECTS:forkunion_static>)
set_target_properties(usearch_static PROPERTIES LINKER_LANGUAGE CXX EXPORT_NAME static)
# Installs name the include directory through `INCLUDES DESTINATION`; `FetchContent` consumers need the source tree's.
target_include_directories(usearch_static INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c>)
# MSVC reads BOM-less UTF-8 in the system code page, so consumers of these Unicode-commented headers need `/utf-8`.
target_compile_options(
    usearch_static INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
)
usearch_setup_target(usearch_static)
# The archive holds the punned objects rather than linking their target, so it names their `dlopen` home itself.
target_link_libraries(usearch_static PRIVATE ${CMAKE_DL_LIBS})

# WASI SDK's `libc++.a` is not position-independent, so WASI builds the static flavor alone.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    set(usearch_libraries_ usearch_static)
else ()
    add_library(usearch_shared SHARED)
    target_link_libraries(usearch_shared PRIVATE ${USEARCH_PUNNED_LIBRARIES})
    add_library(${PROJECT_NAME}::shared ALIAS usearch_shared)
    set_target_properties(usearch_shared PROPERTIES LINKER_LANGUAGE CXX EXPORT_NAME shared)
    target_include_directories(usearch_shared INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c>)
    # Consumers of the shared flavor import its entry points on Windows; the archive needs no decoration.
    target_compile_definitions(usearch_shared INTERFACE USEARCH_SHARED=1)
    target_compile_options(
        usearch_shared INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
    )
    usearch_setup_target(usearch_shared)

    # The objects compile with hidden visibility, so the shared flavor exports the `USEARCH_EXPORT` entry points alone,
    # and the static siblings it links, ForkUnion and yyjson, stay inside it too.
    set_target_properties(
        usearch_shared
        PROPERTIES C_VISIBILITY_PRESET hidden
                   CXX_VISIBILITY_PRESET hidden
                   VISIBILITY_INLINES_HIDDEN ON
    )
    if (APPLE)
        target_link_options(usearch_shared PRIVATE "LINKER:-exported_symbol,_usearch_*")
    elseif (CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
        # `wasm-ld` has no `--exclude-libs`.
    elseif (CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android|FreeBSD)$")
        # The standard library's inline definitions, like `std::bad_variant_access`, keep default visibility under any
        # preset, so only a version script keeps them in.
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/usearch_shared.map" "{ global: usearch_*; local: *; };\n")
        target_link_options(
            usearch_shared PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_BINARY_DIR}/usearch_shared.map"
        )
    elseif (NOT WIN32) # ? PE exports only what `dllexport` marks, and MinGW `lld` rejects the flag
        target_link_options(usearch_shared PRIVATE "LINKER:--exclude-libs,ALL")
    endif ()

    # `SOVERSION` holds the major alone, the only break the C ABI admits.
    set_target_properties(usearch_shared PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
    set(usearch_libraries_ usearch_static usearch_shared)
endif ()
# Like the objects, both libraries build only for the targets that link them, unless `USEARCH_BUILD_LIBRARIES` puts them
# in the default build and the install.
if (USEARCH_BUILD_LIBRARIES)
    set_target_properties(${usearch_libraries_} PROPERTIES EXCLUDE_FROM_ALL OFF)
endif ()

# The behavior tests compile their class cells with the classes' own flags, so every class's variables reach the parent.
set(usearch_class_variables_)
foreach (class_ IN LISTS usearch_cpu_classes_ usearch_nvidia_classes_)
    list(APPEND usearch_class_variables_ usearch_class_${class_}_kept_ usearch_class_${class_}_flags_
         usearch_class_${class_}_definitions_
    )
endforeach ()
return(
    PROPAGATE
    USEARCH_PUNNED_LIBRARIES
    USEARCH_PUNNED_OBJECTS
    usearch_libraries_
    usearch_cpu_classes_
    usearch_nvidia_classes_
    usearch_gpu_gates_
    ${usearch_class_variables_}
)
