"""Generate targets for computed goto dispatch
Reads the instruction definitions from bytecodes.c.
Writes the table to opcode_targets.h by default.
"""

import argparse

from analyzer import (
    Analysis,
    analyze_files,
)
from generators_common import (
    DEFAULT_INPUT,
    ROOT,
)
from cwriter import CWriter
from typing import TextIO


DEFAULT_OUTPUT = ROOT / "Python/opcode_targets.h"


TAIL_CALL_LABELS = (
    "start_frame",
    "resume_frame",
    "pop_4_error",
    "pop_3_error",
    "pop_2_error",
    "pop_1_error",
    "error",
    "exception_unwind",
    "exit_unwind",
    "resume_with_error",
)

INSTRUMENTED_GO_TO_TARGETS = (
    "LOAD_SUPER_ATTR",
    "CALL",
    "CALL_KW",
    "CALL_FUNCTION_EX",
)


def _tail_call_proto(name: str) -> str:
    return f"Py_PRESERVE_NONE_CC static PyObject *_TAIL_CALL_{name}(TAIL_CALL_PARAMS);\n"


def write_opcode_targets(analysis: Analysis, out: CWriter) -> None:
    """Write header file that defines the jump target table"""
    targets = ["&&_unknown_opcode,\n"] * 256
    for name, op in analysis.opmap.items():
        if op < 256:
            targets[op] = f"&&TARGET_{name},\n"
    out.emit("#if !defined(Py_TAIL_CALL_INTERP) || !Py_TAIL_CALL_INTERP\n")
    out.emit("static void *opcode_targets[256] = {\n")
    for target in targets:
        out.emit(target)
    out.emit("};\n")
    out.emit("#else /* Py_TAIL_CALL_INTERP */\n")
    out.emit("static py_tail_call_funcptr INSTRUCTION_TABLE[256];\n\n")
    for label in TAIL_CALL_LABELS:
        out.emit(_tail_call_proto(label))
    out.emit("\n")
    for name in sorted(analysis.instructions.keys()):
        out.emit(_tail_call_proto(name))
    for name in INSTRUMENTED_GO_TO_TARGETS:
        out.emit(_tail_call_proto(f"INSTRUMENTED_BODY_{name}"))
    out.emit(_tail_call_proto("INSTRUMENTED_LINE"))
    out.emit(_tail_call_proto("UNKNOWN_OPCODE"))
    out.emit("\nstatic py_tail_call_funcptr INSTRUCTION_TABLE[256] = {\n")
    tc_targets = ["_TAIL_CALL_UNKNOWN_OPCODE,\n"] * 256
    for name, op in analysis.opmap.items():
        if op < 256:
            tc_targets[op] = f"_TAIL_CALL_{name},\n"
    for target in tc_targets:
        out.emit(target)
    out.emit("};\n")
    out.emit("#endif /* Py_TAIL_CALL_INTERP */\n")

arg_parser = argparse.ArgumentParser(
    description="Generate the file with dispatch targets.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

arg_parser.add_argument(
    "-o", "--output", type=str, help="Generated code", default=DEFAULT_OUTPUT
)

arg_parser.add_argument(
    "input", nargs=argparse.REMAINDER, help="Instruction definition file(s)"
)

if __name__ == "__main__":
    args = arg_parser.parse_args()
    if len(args.input) == 0:
        args.input.append(DEFAULT_INPUT)
    data = analyze_files(args.input)
    with open(args.output, "w") as outfile:
        out = CWriter(outfile, 0, False)
        write_opcode_targets(data, out)
