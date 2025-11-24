#include <fstream>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "xla/tsl/util/command_line_flags.h"
// #include "third_party/gpus/cuda/include/cuda.h"
// #include <cuda_runtime.h>
#include <cuda.h>
#include "tsl/platform/init_main.h"
#include "tsl/platform/logging.h"

namespace {
const char* const kUsage = R"(
Run a kernel from a CUBIN file with given inputs and write the output to a file.

Example:
$ bazel run //xla/tools/dkg:run_kernel -- \
  --cubin=<file> --kernel=<name> --input=<input> --output=<output> --size=<N>
)";
}  // namespace

#define CUDA_CHECK(result) \
  if ((result) != CUDA_SUCCESS) { \
    const char* error_str; \
    cuGetErrorString(result, &error_str); \
    LOG(QFATAL) << result << ": " << error_str; \
  }

int main(int argc, char** argv) {
  std::string cubin_file;
  std::string kernel_name;
  std::string input_file;
  std::string output_file;
  int64_t output_size = 0;
  int64_t num_blocks = 1;
  int64_t num_threads = 32;
  int64_t num_repeats = 1;

  std::vector<tsl::Flag> flag_list = {
    tsl::Flag("cubin", &cubin_file, "Path to the CUBIN or PTX file."),
    tsl::Flag("kernel", &kernel_name, "Name of the kernel to run."),
    tsl::Flag("input", &input_file, "Path to the input file (prefix)."),
    tsl::Flag("output", &output_file, "Path to the output file."),
    tsl::Flag("size", &output_size, "Size of the output (in bytes)."),
    tsl::Flag("blocks", &num_blocks, "Number of kernel blocks."),
    tsl::Flag("threads", &num_threads, "Number of kernel threads per block."),
    tsl::Flag("repeats", &num_repeats, "Number of times to run the kernel."),
  };

  // Parse command line options.
  const std::string kUsageString =
      absl::StrCat(kUsage, "\n\n", tsl::Flags::Usage(argv[0], flag_list));
  bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  tsl::port::InitMain(kUsageString.c_str(), &argc, &argv);
  if (!parse_ok || !output_size) {
    LOG(QFATAL) << kUsageString;
  }

  std::vector<std::string> kernel_data;
  for (int i = 0; i < 100; ++i) {
    std::string filename = absl::StrCat(input_file, ".", i);
    std::ifstream file(filename);
    if (!file.good()) break;
    std::string content((std::istreambuf_iterator<char>(file)),
                        (std::istreambuf_iterator<char>()));
    kernel_data.push_back(std::move(content));
  }
  if (kernel_data.empty()) {
    LOG(QFATAL) << "Input files not found!";
  }
  kernel_data.push_back(std::string(output_size, 0));
  char* output = kernel_data.back().data();

  // Fetch kernel from the CUBIN file.
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUDA_CHECK(cuInit(0));
  CUDA_CHECK(cuDeviceGet(&device, 0));
  CUctxCreateParams ctx_params = {};
  CUDA_CHECK(cuCtxCreate(&context, &ctx_params, 0, device));

  CUmodule module = nullptr;
  CUfunction kernel = nullptr;
  CUDA_CHECK(cuModuleLoad(&module, cubin_file.c_str()));
  CUDA_CHECK(cuModuleGetFunction(&kernel, module, kernel_name.c_str()));

  // Allocate memory and execute the kernel.
  std::vector<CUdeviceptr> device_ptrs(kernel_data.size(), 0);
  for (int i = 0; i < kernel_data.size(); ++i) {
    const auto& data = kernel_data[i];
    CUDA_CHECK(cuMemAlloc(&device_ptrs[i], data.size()));
    CUDA_CHECK(cuMemcpyHtoD(device_ptrs[i], data.data(), data.size()));
  }

  std::vector<void*> kernel_args;
  for (int i = 0; i < device_ptrs.size(); ++i) {
    kernel_args.push_back(&device_ptrs[i]);
  }
  for (int i = 0; i < num_repeats; ++i) {
    CUDA_CHECK(cuLaunchKernel(kernel, num_blocks, 1, 1, num_threads, 1, 1,
                              /*shared=*/0, /*stream=*/0, kernel_args.data(),
                              /*extra=*/NULL));
  }
  CUDA_CHECK(cuMemcpyDtoH(output, device_ptrs.back(), output_size));

  // Write the output to a file.
  std::ofstream file(output_file);
  file.write(output, output_size);
  file.close();
  return 0;
}
