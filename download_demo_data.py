"""Compatibility entry point for deployment.download_demo_data."""
import runpy

if __name__ == "__main__":
    runpy.run_module("deployment.download_demo_data", run_name="__main__")
