from setuptools import setup, find_packages

setup(
    name="violationai",
    version="1.0.0",
    description="Automated Traffic Violation Detection using Computer Vision",
    author="ViolationAI Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "opencv-python>=4.9.0",
        "numpy>=1.26.0",
        "Pillow>=10.0.0",
        "fastapi>=0.111.0",
        "uvicorn>=0.29.0",
        "python-multipart>=0.0.9",
        "python-dotenv>=1.0.1",
        "sqlalchemy>=2.0.0",
        "pandas>=2.2.0",
        "scipy>=1.13.0",
    ],
    extras_require={
        "ml": [
            "ultralytics>=8.2.0",
            "torch>=2.3.0",
            "torchvision>=0.18.0",
            "mediapipe>=0.10.0",
            "easyocr>=1.7.0",
        ],
        "dev": [
            "pytest>=8.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "violationai=pipeline:main",
        ]
    },
)
