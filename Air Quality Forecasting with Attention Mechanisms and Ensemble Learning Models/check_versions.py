import pkg_resources

# ✏️ Add the library names you want to check below
libraries = [
    "numpy",
    "pandas",
    "matplotlib",
    "flask",
    "torch",
    "tensorflow",
    "xgboost"

]

for lib in libraries:
    try:
        version = pkg_resources.get_distribution(lib).version
        print(f"{lib}=={version}")
    except pkg_resources.DistributionNotFound:
        print(f"{lib} is not installed.")
