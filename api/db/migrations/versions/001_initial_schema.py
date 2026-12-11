"""initial schema

Revision ID: 001
Revises:
Create Date: 2026-12-10
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID
import uuid

revision = '001'
down_revision = None

def upgrade():
    op.create_table('users',
        sa.Column('id', UUID(as_uuid=True), primary_key=True, default=uuid.uuid4),
        sa.Column('email', sa.String(255), unique=True, nullable=False),
        sa.Column('hashed_password', sa.String(255), nullable=False),
        sa.Column('role', sa.Enum('public','medical_professional','admin', name='userrole'), default='public'),
        sa.Column('email_verified', sa.Boolean, default=False),
        sa.Column('created_at', sa.DateTime, default=sa.func.now()),
    )
    op.create_table('patients',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('pseudonym_id', sa.String(64), unique=True, nullable=False),
        sa.Column('created_at', sa.DateTime, default=sa.func.now()),
    )
    op.create_table('scans',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('patient_id', UUID(as_uuid=True), sa.ForeignKey('patients.id'), nullable=False),
        sa.Column('uploaded_by', UUID(as_uuid=True), sa.ForeignKey('users.id'), nullable=False),
        sa.Column('status', sa.Enum('pending','processing','complete','failed', name='scanstatus'), default='pending'),
        sa.Column('minio_path', sa.String(512), nullable=False),
        sa.Column('created_at', sa.DateTime, default=sa.func.now()),
    )
    op.create_table('jobs',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('scan_id', UUID(as_uuid=True), sa.ForeignKey('scans.id'), nullable=False),
        sa.Column('agent', sa.String(64), nullable=False),
        sa.Column('status', sa.Enum('pending','started','success','failure', name='jobstatus'), default='pending'),
        sa.Column('celery_task_id', sa.String(255), nullable=True),
        sa.Column('started_at', sa.DateTime, nullable=True),
        sa.Column('completed_at', sa.DateTime, nullable=True),
        sa.Column('result_json', sa.JSON, nullable=True),
    )
    op.create_table('reports',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('scan_id', UUID(as_uuid=True), sa.ForeignKey('scans.id'), unique=True, nullable=False),
        sa.Column('report_json', sa.JSON, nullable=False),
        sa.Column('overall_confidence', sa.Float, nullable=False),
        sa.Column('urgency', sa.String(32), nullable=False),
        sa.Column('disclaimer_shown', sa.Boolean, default=True, nullable=False),
        sa.Column('created_at', sa.DateTime, default=sa.func.now()),
    )
    op.create_table('audit_log',
        sa.Column('id', UUID(as_uuid=True), primary_key=True),
        sa.Column('user_id', UUID(as_uuid=True), sa.ForeignKey('users.id'), nullable=True),
        sa.Column('action', sa.String(128), nullable=False),
        sa.Column('resource_id', sa.String(255), nullable=True),
        sa.Column('timestamp', sa.DateTime, default=sa.func.now()),
        sa.Column('ip_hash', sa.String(64), nullable=True),
    )

def downgrade():
    for t in ['audit_log','reports','jobs','scans','patients','users']:
        op.drop_table(t)
