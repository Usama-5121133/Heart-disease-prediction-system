HEART DISEASE PREDICTION SYSTEM
Folders:
  data/       heart_disease_dataset.csv  (replace with your own CSV, same name, target column "Heart Disease")
  ml/         train.py       - pipeline: preprocessing, 3 models, best model, graphs, saves model
  backend/    app.py         - Flask API
  frontend/   index.html     - Predict page + Dashboard (graphs)
  models/     model.pkl, meta.json (created automatically)
  outputs/    plots/ graphs (created automatically)
Run (VS Code terminal, inside this folder):
  pip install -r requirements.txt
  python run.py
Then open http://127.0.0.1:5000   (Windows shortcut: double-click run.bat)
Retrain: python run.py --retrain
