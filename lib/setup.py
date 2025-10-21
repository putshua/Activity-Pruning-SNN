from setuptools import setup, Extension
from torch.utils import cpp_extension

setup(name='cpp_neuron',
      ext_modules=[cpp_extension.CppExtension('cpp_neuron', ['cpp_neuron.cpp'])],
      cmdclass={'build_ext': cpp_extension.BuildExtension})

