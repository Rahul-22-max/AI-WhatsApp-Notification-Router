"""
Root Entrypoint for AI WhatsApp Message Notification Router.
Invokes code/main.py pipeline execution.
"""

import sys
import os

# Ensure code directory is in sys.path
code_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "code"))
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

from main import run_pipeline

if __name__ == "__main__":
    run_pipeline()
