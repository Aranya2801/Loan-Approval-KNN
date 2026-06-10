from setuptools import setup, find_packages

setup(
    name="loan-approval-knn",
    version="2.0.0",
    author="Aranya",
    description="Advanced ML pipeline for loan approval prediction",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0", "numpy>=1.24.0", "scikit-learn>=1.3.0",
        "imbalanced-learn>=0.11.0", "xgboost>=2.0.0", "lightgbm>=4.0.0",
        "shap>=0.44.0", "matplotlib>=3.7.0", "seaborn>=0.12.0",
        "plotly>=5.18.0", "fastapi>=0.104.0", "uvicorn>=0.24.0",
        "joblib>=1.3.0", "scipy>=1.11.0", "pyyaml>=6.0.0",
    ],
    entry_points={
        "console_scripts": [
            "loan-train=src.train:main",
        ]
    },
)
