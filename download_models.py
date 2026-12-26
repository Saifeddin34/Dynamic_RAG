"""Compatibility entry point for deployment.download_models."""
import runpy

if __name__ == "__main__":
    runpy.run_module("deployment.download_models", run_name="__main__")
