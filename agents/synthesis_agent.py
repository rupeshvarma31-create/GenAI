# agents/synthesis_agent.py
import json
import os
import redis as sync_redis

from agents.celery_app import app


def _get_redis():
    return sync_redis.from_url(os.environ.get("REDIS_URL", "redis://redis:6379/0"))


@app.task(name="agents.synthesis_agent.run_synthesis", bind=True, max_retries=3)
def run_synthesis(self, scan_id: str):
    r = _get_redis()
    try:
        # Collect all 4 results from Redis
        det = r.get(f"result:detection:{scan_id}")
        seg = r.get(f"result:segmentation:{scan_id}")
        cls = r.get(f"result:classification:{scan_id}")
        risk = r.get(f"result:risk:{scan_id}")

        if not all([det, seg, cls, risk]):
            raise self.retry(countdown=5)

        from orchestrator.state import make_initial_state
        from orchestrator.graph import build_graph

        state = make_initial_state(scan_id, scan_id, {})
        state["detection_result"] = json.loads(det)
        state["segmentation_result"] = json.loads(seg)
        state["classification_result"] = json.loads(cls)
        state["risk_result"] = json.loads(risk)

        graph = build_graph()
        final_state = graph.invoke(state)

        report = final_state.get("structured_report", {})
        r.setex(f"report:{scan_id}", 3600, json.dumps(report))

        # Notify WebSocket subscribers
        r.publish(f"scan:{scan_id}", json.dumps({
            "all_complete": True,
            "report": report,
            "overall_confidence": final_state.get("overall_confidence", 0.0),
            "urgency": final_state.get("risk_result", {}).get("urgency", "low"),
        }))
    finally:
        r.close()
