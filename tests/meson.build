# Tests

# Keep assert() active in release/debugoptimized test builds so all test
# assertions always execute and avoid unused-variable noise.
test_cpp_args = ['-DSQLITE_VEC_TESTING=1']
if cpp.get_id() == 'msvc' or cpp.get_id() == 'clang-cl'
  test_cpp_args += ['/UNDEBUG']
else
  test_cpp_args += [
    '-UNDEBUG',
    '-Wno-unused-but-set-variable',
    '-Wno-unused-parameter',
    '-Wno-unused-variable',
  ]
endif

_san_tests = '@0@'.format(get_option('b_sanitize'))
if _san_tests.contains('address')
  add_test_setup('asan',
    env: {
      'ASAN_OPTIONS': 'detect_stack_use_after_return=1:abort_on_error=1:halt_on_error=1:print_stacktrace=1',
      'UBSAN_OPTIONS': 'print_stacktrace=1:halt_on_error=1',
    },
    is_default: true,
  )
elif _san_tests.contains('thread')
  add_test_setup('tsan',
    env: {
      'TSAN_OPTIONS': 'halt_on_error=1:second_deadlock_stack=1:history_size=4',
    },
    is_default: true,
  )
endif

threads_dep = dependency('threads')

test_concepts = executable(
  'test_concepts',
  'test_concepts.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

test_distances = executable(
  'test_distances',
  'test_distances.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

test_utils = executable(
  'test_utils',
  'test_utils.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

test_sqlite_functions = executable(
  'test_sqlite_functions',
  ['test_sqlite_functions.cpp', '../src/sqlite_vec_c_api.cpp'],
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args + ['-DSQLITE_VEC_CPP_TESTING'],
)

test_batch_distance = executable(
  'test_batch_distance',
  'test_batch_distance.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

test_hnsw = executable(
  'test_hnsw',
  'test_hnsw.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

test_tls_linkage = executable(
  'test_tls_linkage',
  [
    'test_tls_linkage.cpp',
    'test_tls_linkage_helper.cpp',
  ],
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)

# Detect if sanitizers are enabled (TSAN/ASAN add significant overhead)
is_sanitized = _san_tests not in ['none', '[]', '']
# Headroom matters: the TSAN suite has been observed at ~690s and the
# coverage/Windows suites at ~200s when healthy, so the old 900/300 limits
# left almost no margin on slow shared runners.
hnsw_timeout = is_sanitized ? 1500 : 600

test('Concepts and VectorView', test_concepts)
test('Distance Metrics', test_distances)
test('Utilities (Array)', test_utils)
test('SQLite Functions (Comprehensive)', test_sqlite_functions, timeout: 60)
test('Batch Distance Operations', test_batch_distance)
test('HNSW Index', test_hnsw, timeout: hnsw_timeout)
test('TLS Linkage (Multi-TU)', test_tls_linkage)

test_quantization = executable(
  'test_quantization',
  'test_quantization.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args + ['-DSQLITE_VEC_CPP_TESTING'],
)
test('Quantization (LVQ + RaBitQ + Two-Stage HNSW)', test_quantization, timeout: hnsw_timeout)

test_persistence_fuzz = executable(
  'test_persistence_fuzz',
  'test_persistence_fuzz.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)
test('Persistence Fuzz (Corrupt Blobs)', test_persistence_fuzz, timeout: 120)

test_adversarial_vectors = executable(
  'test_adversarial_vectors',
  'test_adversarial_vectors.cpp',
  include_directories: inc_dirs,
  dependencies: [sqlite3_dep],
  cpp_args: test_cpp_args,
)
test('Adversarial Vectors (NaN/Inf/Zero)', test_adversarial_vectors, timeout: 120)

test_overflow = executable(
  'test_overflow',
  'test_overflow.cpp',
  dependencies: [sqlite_vec_cpp_dep],
  cpp_args: test_cpp_args,
)
test('vec0 Overflow & Validation', test_overflow, timeout: 120)

test_invariants = executable(
  'test_invariants',
  'test_invariants.cpp',
  dependencies: [sqlite_vec_cpp_dep],
  cpp_args: test_cpp_args,
)
test('Invariants, SIMD Parity, SearchStats & Incremental vec0', test_invariants, timeout: 120)

test_vec0_concurrency_and_rollback = executable(
  'test_vec0_concurrency_and_rollback',
  'test_vec0_concurrency_and_rollback.cpp',
  dependencies: [sqlite_vec_cpp_dep, sqlite3_dep, threads_dep],
  cpp_args: test_cpp_args,
)
test('vec0 Concurrency & Rollback', test_vec0_concurrency_and_rollback, timeout: hnsw_timeout)
