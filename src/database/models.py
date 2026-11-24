"""SQLAlchemy database models for CCTV family security system.

Includes:
- Member: Family member profile
- MemberFace: Registered face photos and feature embedding vectors
- ActivityLog: Detection & tracking history (members and strangers)
- SecurityAlert: Security events and abnormal behavior alerts
"""

from datetime import datetime, timezone
from typing import List, Optional
import numpy as np
from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    LargeBinary,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utc_now() -> datetime:
    """Return current UTC datetime (timezone-naive or UTC)."""
    return datetime.now(timezone.utc)


class Member(Base):
    """Profile of a registered family member or authorized regular visitor."""

    __tablename__ = "members"

    id = Column(Integer, primary_key=True, autoincrement=True)
    full_name = Column(String(100), nullable=False, index=True)
    role = Column(String(50), nullable=False, index=True)  # e.g. Bố, Mẹ, Con cái, Ông, Bà, Người giúp việc
    age = Column(Integer, nullable=True)
    date_of_birth = Column(String(20), nullable=True)  # YYYY-MM-DD
    gender = Column(String(20), nullable=True)  # Nam, Nữ, Khác
    phone_number = Column(String(20), nullable=True)
    safety_notes = Column(Text, nullable=True)  # e.g., Trẻ em cần lưu ý ban công / cầu thang, Người cao tuổi
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    # Relationships
    faces = relationship(
        "MemberFace",
        back_populates="member",
        cascade="all, delete-orphan",
        order_by="MemberFace.id",
    )
    activity_logs = relationship(
        "ActivityLog",
        back_populates="member",
        order_by="ActivityLog.first_seen.desc()",
    )
    alerts = relationship(
        "SecurityAlert",
        back_populates="member",
        order_by="SecurityAlert.created_at.desc()",
    )

    def to_dict(self, include_faces: bool = False) -> dict:
        data = {
            "id": self.id,
            "full_name": self.full_name,
            "role": self.role,
            "age": self.age,
            "date_of_birth": self.date_of_birth,
            "gender": self.gender,
            "phone_number": self.phone_number,
            "safety_notes": self.safety_notes,
            "is_active": self.is_active,
            "face_count": len(self.faces) if self.faces else 0,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_faces and self.faces:
            data["faces"] = [face.to_dict(include_embedding=False) for face in self.faces]
        return data

    def __repr__(self) -> str:
        return f"<Member(id={self.id}, full_name='{self.full_name}', role='{self.role}')>"


class MemberFace(Base):
    """Sample face images and extracted embedding vectors for a family member."""

    __tablename__ = "member_faces"

    id = Column(Integer, primary_key=True, autoincrement=True)
    member_id = Column(
        Integer,
        ForeignKey("members.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_path = Column(String(255), nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # Serialized float32 numpy array
    embedding_dim = Column(Integer, default=512, nullable=False)
    model_name = Column(String(50), default="insightface-arcface", nullable=False)
    quality_score = Column(Float, nullable=True)  # Detection score or face quality score
    is_primary = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    # Relationship
    member = relationship("Member", back_populates="faces")

    def get_embedding_array(self) -> np.ndarray:
        """Deserialize raw binary bytes back to float32 numpy vector."""
        if not self.embedding:
            return np.empty((0,), dtype=np.float32)
        return np.frombuffer(self.embedding, dtype=np.float32)

    def set_embedding_array(self, arr: np.ndarray, model_name: Optional[str] = None):
        """Serialize float32 numpy vector into binary bytes."""
        vec = np.asarray(arr, dtype=np.float32).flatten()
        self.embedding = vec.tobytes()
        self.embedding_dim = int(vec.shape[0])
        if model_name:
            self.model_name = model_name

    def to_dict(self, include_embedding: bool = False) -> dict:
        data = {
            "id": self.id,
            "member_id": self.member_id,
            "image_path": self.image_path,
            "embedding_dim": self.embedding_dim,
            "model_name": self.model_name,
            "quality_score": self.quality_score,
            "is_primary": self.is_primary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if include_embedding and self.embedding:
            data["embedding"] = self.get_embedding_array().tolist()
        return data

    def __repr__(self) -> str:
        return f"<MemberFace(id={self.id}, member_id={self.member_id}, dim={self.embedding_dim}, model='{self.model_name}')>"


class ActivityLog(Base):
    """Presence and movement log for detected people (members and strangers)."""

    __tablename__ = "activity_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=True, index=True)
    track_id = Column(Integer, nullable=False, index=True)
    member_id = Column(
        Integer,
        ForeignKey("members.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    person_name = Column(String(100), default="Stranger", nullable=False)
    is_stranger = Column(Boolean, default=False, nullable=False, index=True)
    confidence = Column(Float, default=0.0, nullable=False)
    camera_id = Column(String(50), default="cam_default", nullable=False)
    location = Column(String(100), nullable=True)  # e.g., Cổng chính, Phòng khách, Sân thượng
    first_seen = Column(DateTime, default=utc_now, nullable=False, index=True)
    last_seen = Column(DateTime, default=utc_now, nullable=False)
    duration_seconds = Column(Float, default=0.0, nullable=False)
    snapshot_path = Column(String(255), nullable=True)

    # Relationship
    member = relationship("Member", back_populates="activity_logs")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "track_id": self.track_id,
            "member_id": self.member_id,
            "person_name": self.person_name,
            "is_stranger": self.is_stranger,
            "confidence": self.confidence,
            "camera_id": self.camera_id,
            "location": self.location,
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "duration_seconds": self.duration_seconds,
            "snapshot_path": self.snapshot_path,
        }

    def __repr__(self) -> str:
        return f"<ActivityLog(id={self.id}, track_id={self.track_id}, name='{self.person_name}', stranger={self.is_stranger})>"


class SecurityAlert(Base):
    """Security alert generated when abnormal behavior or unauthorized presence is detected."""

    __tablename__ = "security_alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_type = Column(
        String(50),
        nullable=False,
        index=True,
    )  # 'stranger_detected', 'loitering', 'zone_intrusion', 'fall_detected', 'curfew_violation'
    severity = Column(
        String(20),
        default="MEDIUM",
        nullable=False,
    )  # 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    member_id = Column(
        Integer,
        ForeignKey("members.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    track_id = Column(Integer, nullable=True)
    camera_id = Column(String(50), default="cam_default", nullable=False)
    location = Column(String(100), nullable=True)
    description = Column(Text, nullable=False)
    evidence_image_path = Column(String(255), nullable=True)
    evidence_video_path = Column(String(255), nullable=True)
    is_resolved = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False, index=True)

    # Relationship
    member = relationship("Member", back_populates="alerts")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "alert_type": self.alert_type,
            "severity": self.severity,
            "member_id": self.member_id,
            "track_id": self.track_id,
            "camera_id": self.camera_id,
            "location": self.location,
            "description": self.description,
            "evidence_image_path": self.evidence_image_path,
            "evidence_video_path": self.evidence_video_path,
            "is_resolved": self.is_resolved,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<SecurityAlert(id={self.id}, type='{self.alert_type}', severity='{self.severity}')>"
