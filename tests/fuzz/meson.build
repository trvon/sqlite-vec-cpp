# libFuzzer harnesses. Clang-only, instrumented project-wide in top-level meson.build
# via -fsanitize=fuzzer-no-link so sqlite-vec-cpp code guides libFuzzer coverage.

if not has_libfuzzer
  subdir_done()
endif

fuzz_args = ['-fsanitize=fuzzer']
fuzz_link_args = ['-fsanitize=fuzzer']

fuzz_targets = {
  'fuzz_parsers': 'fuzz_parsers.cpp',
  'fuzz_persistence': 'fuzz_persistence.cpp',
  'fuzz_hnsw': 'fuzz_hnsw.cpp',
  'fuzz_vec0': 'fuzz_vec0.cpp',
}

foreach name, src : fuzz_targets
  executable(name, src,
    dependencies: [sqlite_vec_cpp_dep],
    cpp_args: fuzz_args,
    link_args: fuzz_link_args,
    install: false,
  )
endforeach
