#!/bin/bash

# Run script that automatically uses the virtual environment

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if venv exists, create if not
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating it..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import uvicorn" 2>/dev/null; then
    echo "Dependencies not installed. Installing..."
    pip install --upgrade pip
    pip install -r requirements.txt
    echo "Dependencies installed!"
fi

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "Warning: .env file not found. Please create it with your API keys."
    echo "See README.md for instructions."
    echo ""
    echo "Creating basic .env file..."
    cat > .env << EOF
# Groq API Key (Required)
GROQ_API_KEY=your_groq_api_key_here

# OpenAI API Key (Optional - for vector embeddings and moderation)
OPENAI_API_KEY=your_openai_api_key_here

# Server Configuration
HOST=0.0.0.0
PORT=8000
EOF
    echo ".env file created. Please edit it and add your API keys!"
    exit 1
fi

# Create directories if they don't exist
mkdir -p resources
mkdir -p cache
mkdir -p chroma_db

# Run the application
echo "Starting Pathfinder Rules Q&A Chatbot..."
echo "Open http://localhost:8000 in your browser"
echo ""
python main.py

