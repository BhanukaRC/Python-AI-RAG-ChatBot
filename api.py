"""FastAPI application for the chatbot."""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.responses import HTMLResponse
from typing import List
import json

from config import settings, validate_environment
from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from search import SearchEngine
from graph import initialize_instances, answer_query

# Initialize FastAPI app
app = FastAPI(title="Pathfinder Rules Q&A Chatbot")

# Initialize components
document_processor = DocumentProcessor()
vector_store_manager = VectorStoreManager()
search_engine = None
graph_initialized = False

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_json(message)
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_json(message)

manager = ConnectionManager()


@app.on_event("startup")
async def startup_event():
    """Initialize the system on startup."""
    global search_engine, graph_initialized
    
    print("Initializing Pathfinder Rules Q&A System...")
    
    # Validate environment
    validate_environment()
    
    # Process documents
    print("Processing PDF documents...")
    chunks = document_processor.process_all_pdfs()
    
    if not chunks:
        print("Warning: No chunks processed. Make sure PDFs are in the resources directory.")
        return
    
    # Create vector store
    print("Creating vector store...")
    vector_store = vector_store_manager.create_or_load_store(chunks, force_recreate=False)
    has_vector_store = vector_store is not None
    if not vector_store:
        print("Warning: Could not create vector store. Falling back to keyword search only")
    
    # Update cache with vector store status (if vector store was created)
    if has_vector_store:
        cache = document_processor.load_cache()
        if cache:
            # Reconstruct chunks from cache
            from document_processor import DocumentChunk
            cached_chunks = [
                DocumentChunk.from_dict(c) if isinstance(c, dict) else None
                for c in cache.get("chunksWithMetadata", cache.get("chunks", []))
            ]
            cached_chunks = [c for c in cached_chunks if c is not None]
            if cached_chunks:
                document_processor.save_cache(
                    cache["documents"],
                    cached_chunks,
                    has_vector_store=True
                )
    
    # Initialize search engine
    search_engine = SearchEngine(vector_store_manager, chunks)
    
    # Initialize graph instances
    initialize_instances(document_processor, vector_store_manager, search_engine)
    graph_initialized = True
    
    print("System initialized and ready!")


@app.get("/")
async def get_home():
    """Serve the chat interface."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Pathfinder Rules Q&A Chatbot</title>
        <meta charset="utf-8">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
            }
            .chat-container {
                width: 90%;
                max-width: 800px;
                height: 90vh;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            .chat-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                text-align: center;
            }
            .chat-header h1 {
                font-size: 24px;
                margin-bottom: 5px;
            }
            .chat-header p {
                font-size: 14px;
                opacity: 0.9;
            }
            .chat-messages {
                flex: 1;
                overflow-y: auto;
                padding: 20px;
                background: #f5f5f5;
            }
            .message {
                margin-bottom: 15px;
                display: flex;
                flex-direction: column;
            }
            .message.user {
                align-items: flex-end;
            }
            .message.bot {
                align-items: flex-start;
            }
            .message-bubble {
                max-width: 70%;
                padding: 12px 16px;
                border-radius: 18px;
                word-wrap: break-word;
            }
            .message.user .message-bubble {
                background: #667eea;
                color: white;
            }
            .message.bot .message-bubble {
                background: white;
                color: #333;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            }
            .message-time {
                font-size: 11px;
                color: #999;
                margin-top: 5px;
                padding: 0 5px;
            }
            .chat-input-container {
                padding: 20px;
                background: white;
                border-top: 1px solid #e0e0e0;
            }
            .chat-input-form {
                display: flex;
                gap: 10px;
            }
            .chat-input {
                flex: 1;
                padding: 12px 16px;
                border: 2px solid #e0e0e0;
                border-radius: 25px;
                font-size: 14px;
                outline: none;
                transition: border-color 0.3s;
            }
            .chat-input:focus {
                border-color: #667eea;
            }
            .send-button {
                padding: 12px 24px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 25px;
                font-size: 14px;
                cursor: pointer;
                transition: transform 0.2s;
            }
            .send-button:hover {
                transform: scale(1.05);
            }
            .send-button:disabled {
                opacity: 0.5;
                cursor: not-allowed;
            }
            .loading {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 3px solid rgba(255,255,255,.3);
                border-radius: 50%;
                border-top-color: white;
                animation: spin 1s ease-in-out infinite;
            }
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
            .status {
                text-align: center;
                padding: 10px;
                font-size: 12px;
                color: #666;
            }
        </style>
    </head>
    <body>
        <div class="chat-container">
            <div class="chat-header">
                <h1>🗡️ Pathfinder Rules Q&A</h1>
                <p>Ask me anything about Pathfinder RPG rules!</p>
            </div>
            <div class="chat-messages" id="messages"></div>
            <div class="chat-input-container">
                <form class="chat-input-form" id="chatForm">
                    <input 
                        type="text" 
                        class="chat-input" 
                        id="messageInput" 
                        placeholder="Ask a question about Pathfinder rules..."
                        autocomplete="off"
                    />
                    <button type="submit" class="send-button" id="sendButton">Send</button>
                </form>
                <div class="status" id="status">Ready</div>
            </div>
        </div>
        <script>
            const ws = new WebSocket(`ws://${window.location.host}/ws`);
            const messagesDiv = document.getElementById('messages');
            const form = document.getElementById('chatForm');
            const input = document.getElementById('messageInput');
            const sendButton = document.getElementById('sendButton');
            const status = document.getElementById('status');
            
            let isConnected = false;
            
            ws.onopen = () => {
                isConnected = true;
                status.textContent = 'Connected';
                addMessage('bot', 'Hello! I\\'m your Pathfinder rules assistant. Ask me anything about the game rules!');
            };
            
            ws.onclose = () => {
                isConnected = false;
                status.textContent = 'Disconnected - Refresh to reconnect';
            };
            
            ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                status.textContent = 'Connection error';
            };
            
            ws.onmessage = (event) => {
                try {
                    console.log('Received message:', event.data);
                    const data = JSON.parse(event.data);
                    console.log('Parsed data:', data);
                    
                    if (data.type === 'answer') {
                        addMessage('bot', data.answer);
                        if (data.confidence !== undefined) {
                            addMessage('bot', `Confidence: ${data.confidence.toFixed(1)}/10`, true);
                        }
                        sendButton.disabled = false;
                        input.disabled = false;
                    } else if (data.type === 'error') {
                        addMessage('bot', 'Error: ' + data.message);
                        sendButton.disabled = false;
                        input.disabled = false;
                    } else if (data.type === 'status') {
                        status.textContent = data.message;
                    } else {
                        console.log('Unknown message type:', data.type);
                    }
                } catch (e) {
                    console.error('Error processing message:', e);
                    addMessage('bot', 'Error processing server response');
                    sendButton.disabled = false;
                    input.disabled = false;
                }
            };
            
            function addMessage(sender, text, isSmall = false) {
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${sender}`;
                
                const bubble = document.createElement('div');
                bubble.className = 'message-bubble';
                if (isSmall) {
                    bubble.style.fontSize = '12px';
                    bubble.style.opacity = '0.7';
                }
                bubble.textContent = text;
                
                const time = document.createElement('div');
                time.className = 'message-time';
                time.textContent = new Date().toLocaleTimeString();
                
                messageDiv.appendChild(bubble);
                messageDiv.appendChild(time);
                messagesDiv.appendChild(messageDiv);
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }
            
            form.addEventListener('submit', (e) => {
                e.preventDefault();
                const message = input.value.trim();
                if (!message) {
                    console.log('Empty message, ignoring');
                    return;
                }
                if (!isConnected) {
                    console.log('WebSocket not connected');
                    status.textContent = 'Not connected - please refresh';
                    return;
                }
                
                console.log('Sending message:', message);
                addMessage('user', message);
                input.value = '';
                sendButton.disabled = true;
                input.disabled = true;
                status.textContent = 'Thinking...';
                
                try {
                    ws.send(JSON.stringify({ type: 'query', message: message }));
                    console.log('Message sent successfully');
                } catch (e) {
                    console.error('Error sending message:', e);
                    addMessage('bot', 'Error sending message. Please try again.');
                    sendButton.disabled = false;
                    input.disabled = false;
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for chat."""
    await manager.connect(websocket)
    print(f"WebSocket client connected. Total connections: {len(manager.active_connections)}")
    
    try:
        while True:
            data = await websocket.receive_text()
            print(f"Received WebSocket message: {data[:100]}...")  # Log first 100 chars
            
            try:
                message = json.loads(data)
            except json.JSONDecodeError as e:
                print(f"Failed to parse JSON: {e}")
                await manager.send_personal_message({
                    "type": "error",
                    "message": "Invalid message format"
                }, websocket)
                continue
            
            if message.get("type") == "query":
                query = message.get("message", "")
                print(f"Processing query: {query[:100]}...")
                
                if not graph_initialized:
                    print("ERROR: Graph not initialized!")
                    await manager.send_personal_message({
                        "type": "error",
                        "message": "System not initialized. Please wait..."
                    }, websocket)
                    continue
                
                # Send status
                await manager.send_personal_message({
                    "type": "status",
                    "message": "Processing your question..."
                }, websocket)
                
                # Process query using graph
                try:
                    print(f"Calling graph.answer_query for: {query}")
                    result = answer_query(query)
                    print(f"Got result: answer length={len(result.get('answer', ''))}, confidence={result.get('confidence', 0)}")
                    
                    if not result:
                        print("ERROR: graph.answer_query returned None!")
                        await manager.send_personal_message({
                            "type": "error",
                            "message": "Failed to generate answer. Please try again."
                        }, websocket)
                    else:
                        await manager.send_personal_message({
                            "type": "answer",
                            "answer": result.get("answer", "No answer generated"),
                            "confidence": result.get("confidence", 0.0),
                            "sources": result.get("sources", [])
                        }, websocket)
                        print("Answer sent to client")
                    
                    await manager.send_personal_message({
                        "type": "status",
                        "message": "Ready"
                    }, websocket)
                    
                except Exception as e:
                    print(f"ERROR in answer_query: {e}")
                    import traceback
                    traceback.print_exc()
                    await manager.send_personal_message({
                        "type": "error",
                        "message": f"Error processing query: {str(e)}"
                    }, websocket)
                    await manager.send_personal_message({
                        "type": "status",
                        "message": "Ready"
                    }, websocket)
            else:
                print(f"Unknown message type: {message.get('type')}")
    
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        import traceback
        traceback.print_exc()
        manager.disconnect(websocket)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "graph_ready": graph_initialized,
        "vector_store_ready": vector_store_manager.get_store() is not None
    }


@app.post("/api/query")
async def query_endpoint(request: Request):
    """REST API endpoint for queries."""
    if not graph_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    data = await request.json()
    query = data.get("query", "")
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    result = answer_query(query)
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port)

