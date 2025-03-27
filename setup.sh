#!/bin/bash
# Setup script for Titanic Survival Prediction

echo "Setting up Titanic Survival Prediction..."

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    uv venv
fi

# Activate and install dependencies
source .venv/bin/activate
pip install -r requirements.txt

echo "Setup complete!"
echo ""
echo "To run the pipeline:"
echo "  python main.py"
echo ""
echo "To run tests:"
echo "  python test_model.py"
