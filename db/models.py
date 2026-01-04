"""SQLAlchemy models for ATP database."""

from datetime import datetime

from sqlalchemy import Column, Float, Index, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class RunModel(Base):
    """SQLAlchemy model for runs table."""

    __tablename__ = "runs"

    run_id = Column(String(64), primary_key=True)
    mode = Column(String(16), nullable=False)  # mono | atp
    task_name = Column(String(256), nullable=False)
    created_at = Column(String(32), nullable=False)  # ISO format
    config_json = Column(Text, nullable=False, default="{}")
    final_status = Column(String(32), nullable=True)
    summary_json = Column(Text, nullable=True)


class TicketModel(Base):
    """SQLAlchemy model for tickets table."""

    __tablename__ = "tickets"

    ticket_id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    parent_id = Column(String(64), nullable=True, index=True)

    objective = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="OPEN", index=True)

    dependencies_json = Column(Text, nullable=False, default="[]")
    assigned_agent = Column(String(64), nullable=True)

    inputs_json = Column(Text, nullable=False, default="[]")
    outputs_json = Column(Text, nullable=False, default="[]")
    artifacts_json = Column(Text, nullable=False, default="[]")

    confidence = Column(Float, nullable=False, default=0.0)
    failure_reason = Column(Text, nullable=True)

    tags_json = Column(Text, nullable=False, default="[]")
    context_json = Column(Text, nullable=False, default="{}")
    metrics_json = Column(Text, nullable=False, default="{}")

    created_at = Column(String(32), nullable=False)
    updated_at = Column(String(32), nullable=False)

    __table_args__ = (
        Index("ix_tickets_run_status", "run_id", "status"),
    )


class EventModel(Base):
    """SQLAlchemy model for events table (audit log)."""

    __tablename__ = "events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), nullable=False, unique=True)
    run_id = Column(String(64), nullable=False, index=True)
    ticket_id = Column(String(64), nullable=True, index=True)
    ts = Column(String(32), nullable=False)  # ISO format
    event_type = Column(String(64), nullable=False, index=True)
    payload_json = Column(Text, nullable=False, default="{}")

    __table_args__ = (
        Index("ix_events_run_ts", "run_id", "ts"),
    )


def create_tables(db_path: str) -> None:
    """Create all tables in the database."""
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)

