"""
FastAPI WhatsApp Webhook Server
Handles incoming WhatsApp messages via AI.Sensy and responds using RAG
"""

import json
import logging
import hashlib
import hmac
from datetime import datetime
from typing import Dict, Optional
import requests
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from rag import RAGEngine

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    with open('config.json', 'r') as f:
        config = json.load(f)
except FileNotFoundError:
    logger.error("config.json not found. Please create it with your AI.Sensy credentials.")
    config = {}

app = FastAPI(
    title="RAG WhatsApp Bot",
    description="WhatsApp chatbot powered by RAG and Mistral-7B",
    version="1.0.0"
)


rag_engine = None


class WhatsAppMessage(BaseModel):
    """Incoming WhatsApp message from AI.Sensy"""
    message_id: str
    from_number: str
    to_number: str
    text: str
    timestamp: Optional[str] = None
    
class WebhookRequest(BaseModel):
    """AI.Sensy webhook payload"""
    event: str
    data: Dict

@app.on_event("startup")
async def startup_event():
    """Initialize RAG engine on startup"""
    global rag_engine
    try:
        rag_engine = RAGEngine()
        logger.info("RAG engine initialized successfully")
        
        # Health check
        health = rag_engine.health_check()
        logger.info(f"RAG health check: {health}")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG engine: {e}")
        
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "service": "RAG WhatsApp Bot",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    if rag_engine:
        rag_health = rag_engine.health_check()
    else:
        rag_health = {"status": "not initialized"}
    
    return {
        "api": "healthy",
        "rag": rag_health,
        "config": {
            "sensy_api_key": "configured" if config.get("sensy_api_key") else "missing",
            "webhook_secret": "configured" if config.get("webhook_secret") else "missing"
        }
    }

def verify_webhook_signature(request_body: bytes, signature: str) -> bool:
    """Verify webhook signature from AI.Sensy"""
    if not config.get("webhook_secret"):
        logger.warning("Webhook secret not configured, skipping verification")
        return True
    
    expected_signature = hmac.new(
        config["webhook_secret"].encode('utf-8'),
        request_body,
        hashlib.sha256
    ).hexdigest()
    
    return hmac.compare_digest(signature, expected_signature)

def send_whatsapp_reply(to_number: str, message: str) -> bool:
    """Send reply via AI.Sensy API"""
    logger.info(f"Sending WhatsApp reply to {to_number}")
    
    if not config.get("sensy_api_key") or not config.get("sensy_api_url"):
        logger.error("AI.Sensy API credentials not configured")
        return False
    
    try:
        headers = {
            "Authorization": f"Bearer {config['sensy_api_key']}",
            "Content-Type": "application/json"
        }
        
        data = {
            "to": to_number,
            "type": "text",
            "text": {
                "body": message
            }
        }
        
        response = requests.post(
            f"{config['sensy_api_url']}/messages",
            headers=headers,
            json=data,
            timeout=30
        )
        
        if response.status_code == 200:
            logger.info(f"Successfully sent message to {to_number}")
            return True
        else:
            logger.error(f"Failed to send message: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        logger.error(f"Error sending WhatsApp message: {e}")
        return False

@app.post("/whatsapp-webhook")
async def whatsapp_webhook(request: Request):
    """Handle incoming WhatsApp messages from AI.Sensy"""
    
    # Get raw body for signature verification
    body = await request.body()
    
    # Verify signature if configured
    # signature = request.headers.get("X-Sensy-Signature", "")
    # if config.get("webhook_secret") and not verify_webhook_signature(body, signature):
    #     logger.warning("Invalid webhook signature")
    #     raise HTTPException(status_code=401, detail="Invalid signature")

    # Verify signature if configured
    signature = request.headers.get("X-Sensy-Signature", "")
    if config.get("webhook_secret"):
    # 👇 Add this line to skip signature verification for testing
        if request.headers.get("X-Test-Bypass") == "true":
            logger.info("Bypassing signature verification for testing")
        elif not verify_webhook_signature(body, signature):
            logger.warning("Invalid webhook signature")
            raise HTTPException(status_code=401, detail="Invalid signature")

    
    # Parse request
    # try:
    #     payload = json.loads(body)
    #     logger.info(f"Received webhook: {payload.get('event', 'unknown')}")
    # except json.JSONDecodeError:
    #     logger.error("Invalid JSON in webhook request")
    #     raise HTTPException(status_code=400, detail="Invalid JSON")




    
    # Handle different event types
    # event_type = payload.get("event")



    try:
        data = json.loads(body)  # Rename to 'data' to represent the full object
        logger.info(f"Received webhook: {data.get('event', 'unknown')}")
    except json.JSONDecodeError:
        logger.error("Invalid JSON in webhook request")
        raise HTTPException(status_code=400, detail="Invalid JSON")

    event_type = data.get("event")
    payload = data.get("payload", {})  # Extract actual payload








    
    if event_type == "message.received":
        # Extract message data
        message_data = payload.get("data", {})
        from_number = message_data.get("from")
        text = message_data.get("text", {}).get("body", "")
        message_id = message_data.get("id")
        
        logger.info(f"Message from {from_number}: {text[:50]}...")
        
        if not text:
            return JSONResponse({"status": "ignored", "reason": "no text content"})
        
        # Check if RAG engine is initialized
        if not rag_engine:
            logger.error("RAG engine not initialized")
            send_whatsapp_reply(
                from_number,
                "I'm sorry, the service is temporarily unavailable. Please try again later."
            )
            return JSONResponse({"status": "error", "reason": "RAG not initialized"})
        
        try:
            # Process with RAG
            logger.info(f"Processing query with RAG: {text}")
            result = rag_engine.query(text)
            
            # Send response
            response_text = result.get("response", "I couldn't find an answer to your question.")
            
            # Truncate if too long for WhatsApp
            if len(response_text) > 4000:
                response_text = response_text[:3997] + "..."
            
            # Send reply
            success = send_whatsapp_reply(from_number, response_text)
            
            # Log interaction
            logger.info(f"Interaction completed - Message ID: {message_id}, Success: {success}")
            
            return JSONResponse({
                "status": "success",
                "message_id": message_id,
                "response_sent": success
            })
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            send_whatsapp_reply(
                from_number,
                "I encountered an error processing your message. Please try again."
            )
            return JSONResponse({"status": "error", "error": str(e)})
    
    elif event_type == "message.sent":
        # Log sent message confirmation
        logger.info("Message sent confirmation received")
        return JSONResponse({"status": "acknowledged"})
    
    elif event_type == "message.delivered":
        # Log delivery confirmation
        logger.info("Message delivered confirmation received")
        return JSONResponse({"status": "acknowledged"})
    
    else:
        logger.info(f"Unhandled event type: {event_type}")
        return JSONResponse({"status": "ignored", "event": event_type})

@app.post("/test-rag")
async def test_rag_endpoint(query: str):
    """Test endpoint for RAG queries"""
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    
    try:
        result = rag_engine.query(query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def main():
    """Run the FastAPI server"""
    port = config.get("server_port", 8000)
    host = config.get("server_host", "0.0.0.0")
    
    logger.info(f"Starting WhatsApp RAG Bot on {host}:{port}")
    logger.info("Make sure Ollama is running with Mistral model loaded")
    logger.info(f"Webhook URL: http://your-domain:{port}/whatsapp-webhook")
    
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()