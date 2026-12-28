#    Copyright (C) 2020  Robert Guetzkow
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>


import bpy
import os
import sys
import subprocess
import importlib
from collections import namedtuple


"""
***********************************************************************************************************************************
***********************************************************************************************************************************

Support for dependencies in Blender add-ons

https://github.com/robertguetzkow/blender-python-examples

***********************************************************************************************************************************
***********************************************************************************************************************************
"""

# 'check' is an optional submodule that must also be importable for the dependency to be considered as installed. It allows
# to detect a package whose compiled part does not match Blender's Python version (after a major Blender update).
Dependency = namedtuple("Dependency", ["module", "package", "name", "check"], defaults=[None])

def import_module(module_name, global_name=None, reload=True):
    """
    Import a module.
    :param module_name: Module to import.
    :param global_name: (Optional) Name under which the module is imported. If None the module_name will be used.
       This allows to import under a different name with the same effect as e.g. "import numpy as np" where "np" is
       the global_name under which the module can be accessed.
    :raises: ImportError and ModuleNotFoundError
    """
    if global_name is None:
        global_name = module_name
    if global_name in globals():
        importlib.reload(globals()[global_name])
    else:
        # Attempt to import the module and assign it to globals dictionary. This allow to access the module under
        # the given name, just like the regular import would.
        globals()[global_name] = importlib.import_module(module_name)


def install_pip():
    """
    Installs pip if not already present. Please note that ensurepip.bootstrap() also calls pip, which adds the
    environment variable PIP_REQ_TRACKER. After ensurepip.bootstrap() finishes execution, the directory doesn't exist
    anymore. However, when subprocess is used to call pip, in order to install a package, the environment variables
    still contain PIP_REQ_TRACKER with the now nonexistent path. This is a problem since pip checks if PIP_REQ_TRACKER
    is set and if it is, attempts to use it as temp directory. This would result in an error because the
    directory can't be found. Therefore, PIP_REQ_TRACKER needs to be removed from environment variables.
    :return:
    """

    try:
        # Check if pip is already installed
        subprocess.run([sys.executable, "-m", "pip", "--version"], check=True)
    except subprocess.CalledProcessError:
        import ensurepip

        ensurepip.bootstrap()
        os.environ.pop("PIP_REQ_TRACKER", None)


def get_user_modules_path():
    """
    Returns Blender's per-user 'scripts/modules' folder, creating it if needed and making sure it can be imported from.
    Blender adds this folder to sys.path at startup, but only if it already exists. Unlike the site-packages folder
    inside the Blender installation, it is not wiped by a Blender update and does not need elevated permissions.
    """
    path = bpy.utils.user_resource('SCRIPTS', path="modules", create=True)
    if not path:
        raise ImportError("Could not create Blender's user scripts/modules folder")
    if path not in sys.path:
        sys.path.append(path)
    return path


def install_and_import_module(module_name, package_name=None, global_name=None):
    """
    Installs the package through pip and attempts to import the installed module.
    :param module_name: Module to import.
    :param package_name: (Optional) Name of the package that needs to be installed. If None it is assumed to be equal
       to the module_name.
    :param global_name: (Optional) Name under which the module is imported. If None the module_name will be used.
       This allows to import under a different name with the same effect as e.g. "import numpy as np" where "np" is
       the global_name under which the module can be accessed.
    :raises: subprocess.CalledProcessError and ImportError
    """
    if package_name is None:
        package_name = module_name

    if global_name is None:
        global_name = module_name

    # Blender disables the loading of user site-packages by default. However, pip will still check them to determine
    # if a dependency is already installed. This can cause problems if the packages is installed in the user
    # site-packages and pip deems the requirement satisfied, but Blender cannot import the package from the user
    # site-packages. Hence, the environment variable PYTHONNOUSERSITE is set to disallow pip from checking the user
    # site-packages. If the package is not already installed for Blender's Python interpreter, it will then try to.
    # The paths used by pip can be checked with `subprocess.run([bpy.app.binary_path_python, "-m", "site"], check=True)`

    # Create a copy of the environment variables and modify them for the subprocess call
    environ_copy = dict(os.environ)
    environ_copy["PYTHONNOUSERSITE"] = "1"

    # Install to the user scripts folder so that the packages survive Blender updates. --upgrade is needed for pip to
    # replace a copy already present in the target folder (for example a broken or outdated one).
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "--target", get_user_modules_path(), package_name],
                   check=True, env=environ_copy)
    importlib.invalidate_caches()

    # Forget any previously loaded copy (for example a broken one that has just been replaced)
    globals().pop(global_name, None)
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            del sys.modules[name]

    # The installation succeeded, attempt to import the module again
    import_module(module_name, global_name)


def import_dependency(dependency):
    """
    Import a dependency, including its 'check' submodule if there is one.
    :raises: ImportError and ModuleNotFoundError
    """
    import_module(module_name=dependency.module, global_name=dependency.name)
    if dependency.check:
        # Plain import, not import_module: some modules (like PIL.Image) do not support being reloaded
        importlib.import_module(dependency.check)


def install_dependencies(dependencies):
    install_pip()
    for dependency in dependencies:
        try:
            import_dependency(dependency)
            continue  # Already installed and working
        except ImportError:
            pass
        install_and_import_module(module_name=dependency.module,
                                  package_name=dependency.package,
                                  global_name=dependency.name)
        import_dependency(dependency)


def import_dependencies(dependencies):
    missing_deps = False
    for dependency in dependencies:
        try:
            import_dependency(dependency)
        except ImportError as err:
            print(f"Missing dependency '{dependency.module}' (either it is not installed, it does not match Blender's Python version, or you need to restart Blender): {err}")
            missing_deps = True
    return not missing_deps