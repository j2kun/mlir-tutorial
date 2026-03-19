"""Module extensions for MLIR Tutorial dependencies."""

load("@bazel_tools//tools/build_defs/repo:git.bzl", "new_git_repository")
load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe")

def _mlir_tutorial_deps_impl(module_ctx):
    """Implementation of the mlir_tutorial_deps module extension."""
    
    # Download LLVM/MLIR using a git repository
    new_git_repository(
        name = "llvm-raw",
        build_file_content = "# empty",
        commit = "092c7ca38f44b25301e6566a28f52c704248e081",
        init_submodules = False,
        remote = "https://github.com/vimarsh6739/llvm-project.git",
    )

mlir_tutorial_deps = module_extension(
    implementation = _mlir_tutorial_deps_impl,
) 
