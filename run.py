"""
START HERE:  python run.py
First run trains the model (about a minute), then the website starts.
Retrain (new data):  python run.py --retrain
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if "--retrain" in sys.argv or not ((ROOT / "models" / "model.pkl").exists()
                                   and (ROOT / "models" / "meta.json").exists()):
    from ml.train import train
    print("Training model... please wait about a minute.")
    train()

from backend.app import app

if __name__ == "__main__":
    print("\nOpen in your browser:  http://127.0.0.1:5000\n")
    app.run(debug=False)
