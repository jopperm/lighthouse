import torch
import argparse

from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager

from lighthouse import utils as lh_utils

def create_pass_pipeline() -> PassManager:
    # Create a pass manager that applies passes to the whole module.
    pm = PassManager.parse(
        """builtin.module(
            func.func(llvm-request-c-wrappers),
            one-shot-bufferize,
            expand-strided-metadata,
            convert-linalg-to-loops,
            lower-affine,
            convert-scf-to-cf,
            convert-to-llvm,
            reconcile-unrealized-casts,
            cse, canonicalize
        )""")
    return pm


# The example's entry point.
def main(args):
    ### Baseline computation ###
    # Create inputs.
    a = torch.randn(16, 32, dtype=torch.float32)
    b = torch.randn(32, 64, dtype=torch.float32)

    # Compute baseline result to verify numerical correctness.
    out_ref = torch.matmul(a, b)

    ### MLIR payload preparation ###
    # Create payload kernel.
    with ir.Context():
        kernel = ir.Module.parseFile('gemm2conv.mlir')

        # Create a pass pipeline and lower the kernel to LLVM dialect.
        pm = create_pass_pipeline()
        pm.run(kernel.operation)

    ### Compilation ###
    # Parse additional libraries if present.
    #
    # External shared libraries, runtime utilities, might be needed to execute
    # the compiled module.
    # The execution engine requires full paths to the libraries.
    mlir_libs = []
    if args.shared_libs:
        mlir_libs += args.shared_libs.split(",")

    # JIT the kernel.
    eng = ExecutionEngine(kernel, opt_level=2, shared_libs=mlir_libs)

    # Initialize the JIT engine.
    #
    # The deferred initialization executes global constructors that might
    # have been created by the module during engine creation (for example,
    # when `gpu.module` is present) or registered afterwards.
    #
    # Initialization is not strictly necessary in this case.
    # However, it is a good practice to perform it regardless.
    eng.initialize()

    def test_gemm(gemm_func_name):
        print(f"Testing {gemm_func_name}")
        # Get the kernel function.
        gemm_func = eng.lookup(gemm_func_name)

        ### Execution ###
        # Create an empty buffer to hold results.
        out = torch.empty_like(out_ref)

        # Execute the kernel.
        args = lh_utils.torch.to_packed_args([a, b, out])
        gemm_func(args)

        ### Verification ###
        # Check numerical correctness.
        if not torch.allclose(out_ref, out, rtol=0.01, atol=0.01):
            print("Error! Result mismatch!")
        else:
            print("Result matched!")
    
    test_gemm("gemm2conv_nchw")
    test_gemm("gemm2conv_nhwc")
    test_gemm("gemm2conv_nhwc_no_transpose")
    test_gemm("gemm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # External shared libraries, runtime utilities, might be needed to
    # execute the compiled module.
    # For example, MLIR runner utils libraries such as:
    #   - libmlir_runner_utils.so
    #   - libmlir_c_runner_utils.so
    #
    # Full paths to the libraries should be provided.
    # For example:
    #   --shared-libs=$LLVM_BUILD/lib/lib1.so,$LLVM_BUILD/lib/lib2.so
    parser.add_argument(
        "--shared-libs",
        type=str,
        help="Comma-separated list of libraries to link dynamically",
    )
    args = parser.parse_args()
    main(args)
