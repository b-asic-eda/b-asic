# Meson matches exact relative paths, not globs. Include cache paths even
# when Python hasn't created them yet at configure time.
cache_dirs = run_command(
  py3, '-c', '''
from pathlib import Path
import sys

root = Path(sys.argv[1])
for directory, dirs, _ in root.walk():
    if "__pycache__" in dirs:
        dirs.remove("__pycache__")
    print(directory.relative_to(root) / "__pycache__")
''', meson.current_source_dir() / 'b_asic',
  check : true,
).stdout().strip().split('\n')

install_subdir(
  'b_asic',
  install_dir : py3.get_install_dir(),
  install_tag : 'python-runtime',
  exclude_directories : cache_dirs + ['code_printer/test', 'code_printer/testbench'],
  exclude_files : [
    '_version.py.in',
    'scheduler_gui/main_window.ui',
    'sfg_gui/gui_interface.ui',
  ],
)

install_data(
  '../logos/small_logo.png',
  install_dir : py3.get_install_dir() / 'b_asic' / 'logos',
  install_tag : 'python-runtime',
)
