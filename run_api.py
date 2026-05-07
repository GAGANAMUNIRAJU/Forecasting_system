"""
Start the FastAPI server.
Run: python run_api.py
Then visit: http://127.0.0.1:8000
"""
import os
import sys
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    uvicorn.run(
        "api.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )
