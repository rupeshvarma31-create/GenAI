# api/websocket/manager.py
from fastapi import WebSocket
from typing import DefaultDict
from collections import defaultdict
import json

class ConnectionManager:
    def __init__(self):
        self._connections: DefaultDict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, scan_id: str, websocket: WebSocket):
        await websocket.accept()
        self._connections[scan_id].append(websocket)

    def disconnect(self, scan_id: str, websocket: WebSocket):
        self._connections[scan_id].remove(websocket)

    async def broadcast(self, scan_id: str, message: dict):
        payload = json.dumps(message)
        dead = []
        for ws in self._connections.get(scan_id, []):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections[scan_id].remove(ws)

manager = ConnectionManager()
