#include <vector>
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/shape_util.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tools/run_hlo_module.pb.h"
#include "xla/tsl/platform/default/statusor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/platform/protobuf.h"

namespace {
const char* const kUsage = R"(
    Compare output of XLA vs Tensor IR.
    
    Example:
    $ bazel run //xla/tools/dkg:output_diff -- <hlo-file> <tensor-ir-out> <xla-out>
    
    Will return 0 if the outputs are close enough, 1 otherwise.
    )";

struct Options {
  std::string hlo_file;
  std::string tensor_ir_out;
  std::string xla_out;
  Options(const std::string& hlo_file, const std::string& tensor_ir_out,
          const std::string& xla_out)
      : hlo_file(hlo_file), tensor_ir_out(tensor_ir_out), xla_out(xla_out) {}
};

absl::Status runMain(const Options& opts) {
  TF_ASSIGN_OR_RETURN(std::unique_ptr<xla::HloModule> hlo_module,
                      xla::LoadModuleFromFile(opts.hlo_file, "hlo", {}));
  VLOG(1) << "hlo_module: " << hlo_module->ToString();
  xla::RunHloModuleLiterals xla_literals;
  if (!tsl::ReadTextOrBinaryProto(tsl::Env::Default(), opts.xla_out,
                                  &xla_literals)
           .ok()) {
    return absl::InternalError("Failed to read xla literals from " + opts.xla_out);
  }
  auto xla_results = xla_literals.iterations(0).result();
  auto output_ty = hlo_module->result_shape().element_type();
  auto output_element_count =
      xla::ShapeUtil::ElementsIn(hlo_module->result_shape());
  std::string tensor_ir_out_buffer;
  // Read the contents of the file opts.tensor_ir_out into the buffer
  if (!tsl::ReadFileToString(tsl::Env::Default(), opts.tensor_ir_out,
                             &tensor_ir_out_buffer)
           .ok()) {
    return absl::InternalError("Failed to read tensor ir out from " + opts.tensor_ir_out);
  }
  switch (output_ty) {
    case xla::PrimitiveType::S32: {
      auto xla_results_int32 = xla_results.s32s();
      auto tensor_ir_out_buffer_int32 = (int32_t*)tensor_ir_out_buffer.data();
      for (int64_t i = 0; i < output_element_count; i++) {
        VLOG(2) << "xla_results_int32[" << i << "]: " << xla_results_int32[i];
        VLOG(2) << "tensor_ir_out_buffer_int32[" << i << "]: " << tensor_ir_out_buffer_int32[i];
        if (xla_results_int32[i] != tensor_ir_out_buffer_int32[i]) {
          VLOG(0) << "xla_results_int32[" << i << "]: " << xla_results_int32[i];
          VLOG(0) << "tensor_ir_out_buffer_int32[" << i << "]: " << tensor_ir_out_buffer_int32[i];
          return absl::InternalError("XLA and tensor ir out differ at index " + std::to_string(i));
        }
      }
      break;
    }
    case xla::PrimitiveType::BF16: {
      std::string xla_results_bf16 = xla_results.bf16s();
      xla::bfloat16* xla_results_bf16_ptr = (xla::bfloat16*)xla_results_bf16.data();
      xla::bfloat16* tensor_ir_out_buffer_bf16 = (xla::bfloat16*)tensor_ir_out_buffer.data();
      for (int64_t i = 0; i < output_element_count; i++) {
        VLOG(2) << "xla_results_bf16[" << i << "]: " << xla_results_bf16_ptr[i];
        VLOG(2) << "tensor_ir_out_buffer_bf16[" << i << "]: " << tensor_ir_out_buffer_bf16[i];
        if (xla_results_bf16_ptr[i] != tensor_ir_out_buffer_bf16[i]) {
          VLOG(0) << "xla_results_bf16[" << i << "]: " << xla_results_bf16_ptr[i];
          VLOG(0) << "tensor_ir_out_buffer_bf16[" << i << "]: " << tensor_ir_out_buffer_bf16[i];
          return absl::InternalError("XLA and tensor ir out differ at index " + std::to_string(i));
        }
      }
      break;
    }
    case xla::PrimitiveType::F32: {
      float* tensor_ir_out_buffer_f32 = (float*)tensor_ir_out_buffer.data();
      for (int64_t i = 0; i < output_element_count; i++) {
        auto xla_result = xla_results.f32s().at(i);
        VLOG(2) << "xla_results_f32[" << i << "]: " << xla_result;
        VLOG(2) << "tensor_ir_out_buffer_f32[" << i << "]: " << tensor_ir_out_buffer_f32[i];
        if (xla_result != tensor_ir_out_buffer_f32[i]) {
          VLOG(0) << "xla_results_f32[" << i << "]: " << xla_result;
          VLOG(0) << "tensor_ir_out_buffer_f32[" << i << "]: " << tensor_ir_out_buffer_f32[i];
          return absl::InternalError("XLA and tensor ir out differ at index " + std::to_string(i));
        }
      }
      break;
    }
    default:
      return absl::InternalError("Unsupported output type: " + std::to_string(output_ty));
  }
  VLOG(0) << "XLA and tensor ir out match";
  return absl::OkStatus();
}
}  // namespace

int main(int argc, char** argv) {
  std::string hlo_file;
  std::string tensor_ir_out;
  std::string xla_out;

  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("hlo-file", &hlo_file, "Input hlo file."),
      tsl::Flag("tensor-ir-out", &tensor_ir_out, "Input tensor ir out file."),
      tsl::Flag("xla-out", &xla_out, "Input xla out file."),
  };

  const std::string kUsageString =
      absl::StrCat(kUsage, "\n\n", tsl::Flags::Usage(argv[0], flag_list));
  bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  if (!parse_ok) {
    LOG(QFATAL) << kUsageString;
  }

  VLOG(1) << "hlo_file: " << hlo_file;
  VLOG(1) << "tensor_ir_out: " << tensor_ir_out;
  VLOG(1) << "xla_out: " << xla_out;

  Options opts(hlo_file, tensor_ir_out, xla_out);
  TF_CHECK_OK(runMain(opts));
  return 0;
}