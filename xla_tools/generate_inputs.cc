#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tools/run_hlo_module.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/platform/init_main.h"
#include "tsl/platform/logging.h"

namespace {
const char* const kUsage = R"(
Generate random inputs and write them to files (binary and proto).

Example:
$ bazel run //xla/tools/dkg:generate_inputs -- <file> [--output_dir=<dir>]

Will generate:
1) <file>: `RunHloModuleLiterals` proto compatible with `run_hlo_module` tool.
2) <file>.0: binary data for 0th input (1024x2 bytes).
3) <file>.1: binary data for 1st input (256x4 bytes).

Options:
  --output_dir: Optional directory to write output files. If not specified,
                files are written to the same directory as the input HLO file.
)";
}  // namespace

int main(int argc, char** argv) {
  int64_t value_range = 10;
  int64_t random_seed = 42;
  std::string output_file;
  std::string output_dir;

  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("range", &value_range, "Value range for the inputs."),
      tsl::Flag("seed", &random_seed, "Random seed for the inputs."),
      tsl::Flag("output_dir", &output_dir, "Output directory for generated files."),
  };

  // Parse command line options and arguments.
  const std::string kUsageString =
      absl::StrCat(kUsage, "\n\n", tsl::Flags::Usage(argv[0], flag_list));
  bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  std::unique_ptr<xla::HloModule> module =
      *xla::LoadModuleFromFile(argv[1], "hlo", {});

  if (module->computation_count() != 1) {
    LOG(QFATAL) << "Module must have exactly one computation";
  }
  std::vector<xla::Shape> inputs;

  auto computation = module->entry_computation();
  for (const auto& instruction : computation->parameter_instructions()) {
    auto element_count = xla::ShapeUtil::ElementsIn(instruction->shape());
    VLOG(0) << "Element count: " << element_count;
    inputs.push_back(instruction->shape());
  }
  // for (int i = 2; i < argc; ++i) {
  //   std::vector<std::string> parts = absl::StrSplit(argv[i], ':');
  //   auto type = xla::primitive_util::StringToPrimitiveType(parts[0]);
  //   int64_t size = parts.size() > 1 ? std::stoll(parts[1]) : 0;
  //   if (type.ok() && size > 0) {
  //     inputs.emplace_back(*type, size);
  //   } else {
  //     parse_ok = false;
  //   }
  // }
  tsl::port::InitMain(kUsageString.c_str(), &argc, &argv);
  if (!parse_ok || argc <= 1) {
    LOG(QFATAL) << kUsageString;
  }
  std::string computation_name(computation->name());
  std::string input_filename(argv[1]);
  std::string clean_computation_name =
      std::regex_replace(computation_name, std::regex("\\W"), std::string("_"));
  output_file = absl::StrCat(*absl::StrSplit(input_filename, ".hlo").begin(),
                             "_", clean_computation_name);
  
  // If output_dir is specified, move the output file to that directory
  if (!output_dir.empty()) {
    std::filesystem::path base = std::filesystem::path(output_file).filename();
    output_file = (std::filesystem::path(output_dir) / base).string();
    // Ensure output directory exists
    std::filesystem::create_directories(output_dir);
  }

  // Generate random input literals.
  std::vector<xla::Literal> xla_literals;
  std::vector<xla::Literal> tensor_ir_literals;
  std::minstd_rand0 engine(random_seed);
  for (const auto& shape : inputs) {
    // auto shape = xla::ShapeUtil::MakeShape(type, {size});
    bool is_signed =
        xla::primitive_util::IsSignedIntegralType(shape.element_type());
    auto literal = xla::MakeFakeLiteral(
        shape, &engine,
        std::make_pair(is_signed ? -value_range : 0, value_range),
        /*is_sorted=*/false, /*no_duplicates=*/false, /*use_large_range=*/true,
        /*max_bits_of_precision=*/std::nullopt);
    CHECK(literal.ok());
    xla_literals.push_back(literal->Clone());
    xla::Shape flattened_shape = xla::ShapeUtil::MakeShape(
        shape.element_type(), {xla::ShapeUtil::ElementsIn(shape)});
    auto flattened_literal = literal->BitcastConvert(flattened_shape);
    CHECK(flattened_literal.ok());
    tensor_ir_literals.push_back(std::move(*flattened_literal));
  }
  {
    std::string literal_str;
    for (const auto& literal : xla_literals) {
      literal_str += literal.ToString() + ", ";
    }
  }

  // Write literals to the output files.
  for (int i = 0; i < tensor_ir_literals.size(); ++i) {
    std::string filename = absl::StrCat(output_file, ".", i);
    {
      VLOG(0) << "Writing cuda tile literals to " << filename;
      std::ofstream file(filename, std::ios::binary);
      file.write(static_cast<const char*>(tensor_ir_literals[i].untyped_data()),
                 tensor_ir_literals[i].size_bytes());
      file.close();
    }
    {
      VLOG(0) << "Writing cuda tile literals text file to "
              << filename + ".txt";
      std::ofstream file2(filename + ".txt");
      std::string tensor_ir_literal_str = tensor_ir_literals[i].ToString();
      file2.write(tensor_ir_literal_str.c_str(), tensor_ir_literal_str.size());
      file2.close();
    }
  }

  xla::RunHloModuleIterationLiterals literals_proto;
  for (const auto& literal : xla_literals) {
    *literals_proto.add_arguments() = literal.ToProto();
  }
  VLOG(0) << "Writing xla literals to " << output_file + ".xla";
  auto result = tsl::WriteBinaryProto(tsl::Env::Default(), output_file + ".xla",
                                      literals_proto);
  CHECK(result.ok());
  VLOG(0) << "Writing xla literals text file to " << output_file + ".xla.txt";
  result = tsl::WriteTextProto(tsl::Env::Default(), output_file + ".xla.txt",
                               literals_proto);
  CHECK(result.ok());
  return 0;
}
