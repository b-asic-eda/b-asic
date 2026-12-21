project(
  'apytypes-core', 'cpp',
  version: '0.5.1',
  meson_version: '>=1.1',
  default_options: ['cpp_std=c++17'],
)

apytypes_license = files('LICENSE.txt')

# Only scalar arithmetic is needed by the simulator. No APyTypes Python module,
# array kernels, Highway dispatch, or additional Python type registrations.
apytypes_core_dep = declare_dependency(
  sources: files(
    'src/apyfixed.cc',
    'src/apycfixed.cc',
    'src/apyfloat.cc',
    'src/apycfloat.cc',
    'src/apytypes_common.cc',
    'src/apytypes_mp.cc',
  ),
  include_directories: include_directories('src'),
  compile_args: ['-DCOMPILER_LIMB_SIZE=NATIVE', '-DAPYTYPES_SCALAR_ONLY'],
  dependencies: [
    dependency('nanobind', version: '>=3.1.0'),
    dependency('bshoshany-thread-pool'),
    subproject('fmt').get_variable('fmt_header_only_dep'),
  ],
)
meson.override_dependency('apytypes-core', apytypes_core_dep)
