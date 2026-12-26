"""Compatibility entry point for deployment.download_large."""
import runpy

if __name__ == "__main__":
    runpy.run_module("deployment.download_large", run_name="__main__")
