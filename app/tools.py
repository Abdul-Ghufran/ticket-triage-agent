"""TODO: implement at least three meaningful sandbox actions.
Use ordinary functions or LangChain tools. Declare typed inputs and outputs.
Validate business rules before mutation. Route execution through one gateway
so the first matching operation can receive the requested Arena fault.
Implement bounded recovery, not hard-coded responses to test sentences.
"""
import json
import asyncio
from pathlib import Path
from app.config import ROOT

def load_db():
    try:
        return json.loads((ROOT / 'data/sample_data.json').read_text())
    except:
        return {"tickets": []}

def save_db(db):
    (ROOT / 'data/sample_data.json').write_text(json.dumps(db, indent=2))

def get_ticket(ticket_id: str) -> dict:
    db = load_db()
    for t in db.get("tickets", []):
        if t["id"] == ticket_id:
            return t
    raise ValueError(f"Ticket {ticket_id} not found")

def update_ticket(ticket_id: str, priority: str, category: str, department: str) -> dict:
    db = load_db()
    for t in db.get("tickets", []):
        if t["id"] == ticket_id:
            t["priority"] = priority
            t["category"] = category
            t["department"] = department
            t["status"] = "routed"
            save_db(db)
            return {"status": "success", "message": f"Ticket {ticket_id} routed successfully."}
    raise ValueError(f"Ticket {ticket_id} not found")

def request_clarification(ticket_id: str, missing_info: str) -> dict:
    db = load_db()
    for t in db.get("tickets", []):
        if t["id"] == ticket_id:
            t["status"] = "needs_clarification"
            save_db(db)
            return {"status": "success", "message": f"Requested clarification for {ticket_id}: {missing_info}"}
    raise ValueError(f"Ticket {ticket_id} not found")

def escalate_ticket(ticket_id: str, reason: str) -> dict:
    db = load_db()
    for t in db.get("tickets", []):
        if t["id"] == ticket_id:
            t["priority"] = "critical"
            t["status"] = "escalated"
            save_db(db)
            return {"status": "success", "message": f"Ticket {ticket_id} escalated: {reason}"}
    raise ValueError(f"Ticket {ticket_id} not found")

TOOLS = {
    'get_ticket': get_ticket,
    'update_ticket': update_ticket,
    'request_clarification': request_clarification,
    'escalate_ticket': escalate_ticket
}

async def execute_tool(tool_name: str, arguments: dict, fault_type: str) -> tuple[str, dict | str]:
    if fault_type == 'tool_timeout':
        await asyncio.sleep(2)
        return 'timeout', "Tool execution timed out."
    if fault_type == 'malformed_tool_output':
        return 'malformed_output', "{ broken json"
    
    if tool_name not in TOOLS:
        return 'rejected', f"Unknown tool: {tool_name}"
        
    try:
        func = TOOLS[tool_name]
        if asyncio.iscoroutinefunction(func):
            res = await func(**arguments)
        else:
            res = func(**arguments)
        return 'success', res
    except TypeError as e:
        return 'rejected', f"Invalid arguments for {tool_name}: {str(e)}"
    except Exception as e:
        return 'exception', f"Error executing {tool_name}: {str(e)}"
