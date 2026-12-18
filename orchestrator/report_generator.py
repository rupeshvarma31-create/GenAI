# orchestrator/report_generator.py
import json
import anthropic
from orchestrator.state import ScanAnalysisState

DISCLAIMER = "These findings are preliminary and must be reviewed by a qualified medical professional before any clinical decisions are made."

SYSTEM_PROMPT = (
    "You are a clinical radiology AI assistant generating structured reports "
    "for review by qualified radiologists. Never diagnose — always frame "
    "findings as requiring clinical confirmation. "
    f"End your summary with: '{DISCLAIMER}'"
)

REPORT_SCHEMA = {
    "summary": "string — 2-3 sentence clinical summary ending with the disclaimer",
    "findings": "array of {observation: string, location: string, confidence: float}",
    "differential_diagnosis": "array of strings",
    "risk_assessment": "string — narrative risk description",
    "recommended_next_steps": "array of strings",
    "confidence_statement": "string — explicit uncertainty disclosure",
    "radiologist_flags": "array of strings — items needing human review",
    "disclaimer": "string — must equal the mandatory disclaimer verbatim",
    "citations": "array of {doc_title: string, source: string, snippet: string} — cite the retrieved references used",
}


def _build_prompt(state: ScanAnalysisState) -> str:
    det = state["detection_result"] or {}
    seg = state["segmentation_result"] or {}
    cls = state["classification_result"] or {}
    risk = state["risk_result"] or {}
    flags = state["conflict_flags"]
    confidence = state["overall_confidence"]
    evidence = state.get("evidence_chunks") or []

    evidence_block = "\n".join(
        f"[{e['doc_title']}] (source: {e['source']}): {e['content']}"
        for e in evidence
    ) or "No external references retrieved."

    return f"""Analyze the following AI agent results and generate a structured radiology report.

Detection: {det.get('present', 'unknown')} tumor presence, {det.get('confidence', 0)*100:.1f}% confidence
Segmentation: Whole tumor {seg.get('whole_tumor_volume_cm3', 0):.1f} cm³, consensus Dice {seg.get('dice_consensus', 0):.2f}
Classification: {cls.get('tumor_type', 'unknown')} tumor, WHO Grade {cls.get('grade', 'unknown')}, {cls.get('confidence', 0)*100:.1f}% confidence
Risk Score: {risk.get('risk_score', 0):.1f}/100 ({risk.get('urgency', 'unknown')} urgency)
Overall Confidence: {confidence*100:.1f}%
Conflict Flags: {', '.join(flags) if flags else 'None'}

Retrieved clinical references — ground your findings in these and cite as [doc_title]:
{evidence_block}

Return a JSON object matching this schema exactly:
{json.dumps(REPORT_SCHEMA, indent=2)}

The disclaimer field MUST be: "{DISCLAIMER}"
"""


def generate_report(state: ScanAnalysisState) -> dict:
    client = anthropic.Anthropic()
    prompt = _build_prompt(state)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text
    report = json.loads(raw)
    report["disclaimer"] = DISCLAIMER
    report.setdefault("citations", [])
    return report
