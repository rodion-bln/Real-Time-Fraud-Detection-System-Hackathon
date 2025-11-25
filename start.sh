#!/usr/bin/env bash
# =============================================
# Fraud Detection Setup & Run Script
# =============================================

set -e  # stop on first error
PROJECT_DIR="/home/noidor/hackathon/EO13"
ARTIFACTS_DIR="$PROJECT_DIR/artifacts"
CSV_FILE="${1:-hackathon_train.csv}"  # dataset for training (default: transactions.csv)
PYTHON_BIN="python3"
VENV_DIR="$PROJECT_DIR/.venv"

echo "🚀 Starting Fraud Detection Environment Setup..."

# ---------------------------------------------------
# 1. Check Python
# ---------------------------------------------------
if ! command -v $PYTHON_BIN &> /dev/null; then
    echo "❌ Python not found. Please install Python 3.10+."
    exit 1
fi
echo "✅ Python found: $($PYTHON_BIN --version)"

# ---------------------------------------------------
# 2. Create Virtual Environment
# ---------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "📦 Creating virtual environment..."
    $PYTHON_BIN -m venv "$VENV_DIR"
else
    echo "ℹ️ Virtual environment already exists."
fi

source "$VENV_DIR/bin/activate"
echo "✅ Virtual environment activated."

# ---------------------------------------------------
# 3. Install Requirements
# ---------------------------------------------------
if [ ! -f "$PROJECT_DIR/requirements.txt" ]; then
cat > "$PROJECT_DIR/requirements.txt" <<EOF
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.5.2
joblib==1.4.2
torch==2.3.0
torchvision==0.18.0
torchaudio==2.3.0
tqdm==4.66.5
urllib3==2.2.2
requests==2.32.3
sseclient-py==1.8.0
EOF
fi

echo "📦 Installing dependencies..."
pip install --upgrade pip
pip install -r "$PROJECT_DIR/requirements.txt"
echo "✅ Dependencies installed."

# ---------------------------------------------------
# 4. Prepare Artifacts Directory
# ---------------------------------------------------
mkdir -p "$ARTIFACTS_DIR"
echo "📁 Artifacts directory ready: $ARTIFACTS_DIR"

# ---------------------------------------------------
# 5. Train Model (if CSV exists)
# ---------------------------------------------------
if [ -f "$CSV_FILE" ]; then
    echo "🎓 Training model from $CSV_FILE..."
    python3 train_fraud_detector.py --csv "$CSV_FILE" --artifacts_dir "$ARTIFACTS_DIR"
    echo "✅ Model training completed."
else
    echo "⚠️ No CSV file provided ($CSV_FILE). Skipping training."
fi

# ---------------------------------------------------
# 6. Run Stream Fraud Predictor
# ---------------------------------------------------
echo "🌐 Starting real-time fraud detection..."
export API_KEY="34863628c42b6f674f5e663651b0f179726d2924bdbacf219fe03af77a5bfc5d"
export STREAM_URL="https://95.217.75.14:8443/stream"
export FLAG_URL="https://95.217.75.14:8443/api/flag"
export ARTIFACTS_DIR="$ARTIFACTS_DIR"
export OUTPUT_FILE="$PROJECT_DIR/realtime_predictions.csv"
export THRESHOLD=0.3
export WORKERS=6

python3 stream_fraud_predictor_ohe.py
