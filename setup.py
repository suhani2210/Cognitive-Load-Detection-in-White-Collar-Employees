from setuptools import setup, find_packages

setup(
    name="clare-cl",
    version="1.0.0",
    description="Two-stage cognitive load estimation via sensor knowledge distillation",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "numpy>=1.24", "pandas>=2.0", "scipy>=1.11",
        "scikit-learn>=1.4", "xgboost>=2.0", "lightgbm>=4.3",
        "optuna>=3.6", "matplotlib>=3.8",
    ],
)
