load("//xla:xla.default.bzl", "xla_cc_binary")

xla_cc_binary(
    name = "generate_inputs",
    srcs = ["generate_inputs.cc"],
    deps = [
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla/tools:run_hlo_module_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:command_line_flags",
        "@tsl//tsl/platform:platform_port",
        "//xla/tools:hlo_module_loader",
    ]
)

xla_cc_binary(
    name = "run_kernel",
    srcs = ["run_kernel.cc"],
    deps = [
        # "//xla/tsl/cuda",
        "@local_config_cuda//cuda:cuda_driver",
        "@local_config_cuda//cuda:cuda_headers",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:command_line_flags",
        "@tsl//tsl/platform:platform_port",
    ]
)

xla_cc_binary(
    name = "extract_fusions",
    srcs = ["extract_fusions.cc"],
    deps = [
        "//xla/tools:hlo_module_loader",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_binary(
    name = "output_diff",
    testonly = True,
    srcs = ["output_diff.cc"],
    deps = [
        "//xla/tools:hlo_module_loader",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "//xla/tools:run_hlo_module_proto_cc",
        "@tsl//tsl/platform:protobuf",
    ]
)
