from glob import glob

from setuptools import find_packages, setup

setup(
    name="imu_calib_ros",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/imu_calib_ros"],
        ),
        ("share/imu_calib_ros", ["package.xml"]),
        ("share/imu_calib_ros/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    entry_points={
        "console_scripts": [
            "imu_calibration_node = imu_calib.node:main",
        ],
    },
)
