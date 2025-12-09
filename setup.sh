#!/bin/bash

# Setup script for Pathfinder Q&A System

echo "Setting up Pathfinder Rules Q&A System..."

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip3 install --upgrade pip
pip3 install -r requirements.txt

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "Creating .env file..."
    cat > .env << EOF
# Groq API Key (Required)
GROQ_API_KEY=your_groq_api_key_here

# OpenAI API Key (Optional - for vector embeddings and moderation)
OPENAI_API_KEY=your_openai_api_key_here

# Server Configuration
HOST=0.0.0.0
PORT=8000
EOF
    echo "Please edit .env and add your API keys!"
else
    echo ".env file already exists"
fi

# Create directories
mkdir -p resources
mkdir -p cache
mkdir -p chroma_db

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your API keys"
echo "2. Place PDF files in the resources/ directory"
echo "3. Run: ./run.sh  (or activate venv and run: python main.py)"
echo "4. Open http://localhost:8000 in your browser"
echo ""
echo "Note: The virtual environment is in ./venv"
echo "      Always activate it before running: source venv/bin/activate"
echo "      Or use ./run.sh which does this automatically"

