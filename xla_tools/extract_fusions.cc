#include <iostream>
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_layout.h"
#include "xla/tools/hlo_module_loader.h"
#include <fstream>
#include <filesystem>

std::string toString(xla::HloOpcode opcode) {
    switch(opcode) {
        case xla::HloOpcode::kFusion: return "Fusion";
        case xla::HloOpcode::kAdd: return "Add";
        case xla::HloOpcode::kMultiply: return "Mul";
        case xla::HloOpcode::kSlice: return "Slice";
        case xla::HloOpcode::kParameter: return "Parameter";
        case xla::HloOpcode::kConstant: return "Constant";
        case xla::HloOpcode::kMaximum: return "Max";
        case xla::HloOpcode::kMinimum: return "Min";
        case xla::HloOpcode::kTranspose: return "Transpose";
        case xla::HloOpcode::kConvert: return "Convert";
        case xla::HloOpcode::kReducePrecision: return "ReducePrecision";
        case xla::HloOpcode::kBroadcast: return "Broadcast";
        case xla::HloOpcode::kDivide: return "Div";
        case xla::HloOpcode::kCos: return "Cos";
        case xla::HloOpcode::kSin: return "Sin";
        case xla::HloOpcode::kTuple: return "Tuple";
        case xla::HloOpcode::kCompare: return "Compare";
        case xla::HloOpcode::kSubtract: return "Sub";
        case xla::HloOpcode::kSqrt: return "Sqrt";
        case xla::HloOpcode::kPower: return "Pow";
        case xla::HloOpcode::kSelect: return "Select";
        case xla::HloOpcode::kIota: return "Iota";
        case xla::HloOpcode::kBitcast: return "Bitcast";
        case xla::HloOpcode::kNegate: return "Neg";
        case xla::HloOpcode::kAnd: return "And";
        case xla::HloOpcode::kLog: return "Log";
        case xla::HloOpcode::kRsqrt: return "Rsqrt";
        case xla::HloOpcode::kExp: return "Exp";
        default: return "Unknown";
    }
}

bool IsIdentical(xla::HloComputation* computation1, xla::HloComputation* computation2) {
  return computation1->Equal(*computation2, true);
}

bool IsDone(xla::HloComputation* computation, absl::flat_hash_map<xla::HloComputation*, int> &computation_count) {
    for(auto refComputation : computation_count) {
        if(IsIdentical(computation, refComputation.first)) {
            computation_count[refComputation.first] = refComputation.second + 1;
            return true;
        }
    }
    computation_count[computation] = 1;
    return false;
}

void dump(xla::HloComputation* computation, std::string workspace_dir) {
    std::filesystem::path path(workspace_dir);
    std::ofstream out(path / (std::string(computation->name()) + ".hlo"));
    xla::HloModule module(std::string(computation->name()) + "_module", xla::HloModuleConfig());
    
    // Clone the computation using HloCloneContext
    // This automatically handles embedded/called computations
    xla::HloCloneContext context(&module, "");
    module.AddEntryComputation(computation->CloneInContext(context));
    
    out << module.ToString();
    out.close();
}

int main(int argc, char** argv) {

    VLOG(0) << "Starting extract fusions";
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <hlo_file> <workspace_dir>" << std::endl;
        return 1;
    }

    VLOG(0) << "Extracting fusions from " << argv[1] << " to " << argv[2];

    std::string hlo_file = argv[1];
    std::string workspace_dir = argv[2];
    std::unique_ptr<xla::HloModule> module = *xla::LoadModuleFromFile(hlo_file, "hlo", {});

    absl::flat_hash_map<xla::HloComputation*, int> computation_count;

    for(auto computation : module->computations()) {
        bool skip = false;
        std::set<xla::HloOpcode> opcodes;
        bool has_valid_parameter = false;
        for(auto instruction : computation->instructions()) {
            if(instruction->opcode() == xla::HloOpcode::kParameter) {
                // If there is a single tuple parameter, we cannot handle it.
                if(instruction->shape().IsTuple()) {
                    has_valid_parameter = false;
                    break;
                }
                // If all the dimensions are 0, we need not run this. Super simple case, so we can skip it.
                if(instruction->shape().dimensions().size() != 0) {
                    has_valid_parameter = true;
                }
            }
        }
        if(!has_valid_parameter) continue;
        for(auto instruction : computation->instructions()) {
            skip |= instruction->opcode() == xla::HloOpcode::kFusion;
            skip |= instruction->opcode() == xla::HloOpcode::kReduceScatter;
            skip |= instruction->opcode() == xla::HloOpcode::kReduce;
            skip |= instruction->opcode() == xla::HloOpcode::kPad;
            skip |= instruction->opcode() == xla::HloOpcode::kReduceWindow;
            skip |= instruction->opcode() == xla::HloOpcode::kDot;
            // skip |= instruction->opcode() == xla::HloOpcode::kConcatenate;  // pyhlo supports concatenate
            // skip |= instruction->opcode() == xla::HloOpcode::kSqrt;  // pyhlo now supports sqrt
            // skip |= instruction->opcode() == xla::HloOpcode::kRsqrt;  // pyhlo now supports rsqrt
            skip |= instruction->opcode() == xla::HloOpcode::kScatter;
            skip |= instruction->opcode() == xla::HloOpcode::kGather;
            skip |= instruction->opcode() == xla::HloOpcode::kDynamicUpdateSlice;
            // skip |= instruction->opcode() == xla::HloOpcode::kDynamicSlice;  // pyhlo supports dynamic-slice
            opcodes.insert(instruction->opcode());
        }
        if(skip) {
            VLOG(1) << "Skipping " << computation->name() << " because it has invalid opcodes";
            continue;
        }
        if(computation->instruction_count() < 3) {
            VLOG(1) << "Skipping " << computation->name() << " because it has less than 3 instructions";
            continue;
        }
        if(computation->root_instruction()->shape().IsTuple()) {
            VLOG(1) << "Skipping " << computation->name() << " because it has a tuple root";
            continue;
        }
        if(IsDone(computation, computation_count)) {
            VLOG(1) << "Skipping " << computation->name() << " because it has already been dumped";
            continue;
        }
        dump(computation, workspace_dir);
    }
    auto workspace_path = std::filesystem::path(workspace_dir);
    std::ofstream out(workspace_path / "computation_count.csv");
    out << "Computation, Count" << std::endl;
    for(auto computation : computation_count) {
        out << computation.first->name() << ", " << computation.second << std::endl;
    }
    out.close();
    return 0;
}