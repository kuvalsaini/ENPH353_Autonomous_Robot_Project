import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'time_trials_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'models'), glob('models/*.keras')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fizzer',
    maintainer_email='ahandhingra@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "driver_node = time_trials_pkg.driver_node:main",
            "hsv_tuner = time_trials_pkg.hsv_tuner:main",
            "clue_reader = time_trials_pkg.clue_reader:main",
            "width_logger = time_trials_pkg.width_logger:main",
            "grass_tuner = time_trials_pkg.grass_tuner:main",
            "lab_tuner = time_trials_pkg.grass_tuner:main_lab",
            "tunnel_tuner = time_trials_pkg.tunnel_tuner:main",
            "path_recorder = time_trials_pkg.path_recorder:main",
        ],
    },
)
