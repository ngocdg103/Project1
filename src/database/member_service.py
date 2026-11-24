"""MemberService: CRUD and Face Vector Search operations for Family Members."""

import os
import shutil
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import or_, desc

from src.database.models import Member, MemberFace, ActivityLog, SecurityAlert


class MemberService:
    """Service providing family member management and face recognition database operations."""

    def __init__(self, db: Session, base_faces_dir: Optional[str] = None):
        """Initialize MemberService.
        
        Args:
            db: SQLAlchemy session.
            base_faces_dir: Directory to save member face images (default: data/members).
        """
        self.db = db
        if base_faces_dir is None:
            self.base_faces_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "data", "members")
            )
        else:
            self.base_faces_dir = os.path.abspath(base_faces_dir)
        os.makedirs(self.base_faces_dir, exist_ok=True)

    # =========================================================================
    # 1. MEMBER CRUD OPERATIONS
    # =========================================================================

    def create_member(
        self,
        full_name: str,
        role: str,
        age: Optional[int] = None,
        date_of_birth: Optional[str] = None,
        gender: Optional[str] = None,
        phone_number: Optional[str] = None,
        safety_notes: Optional[str] = None,
    ) -> Member:
        """Create a new family member profile."""
        member = Member(
            full_name=full_name.strip(),
            role=role.strip(),
            age=age,
            date_of_birth=date_of_birth,
            gender=gender,
            phone_number=phone_number,
            safety_notes=safety_notes,
            is_active=True,
        )
        self.db.add(member)
        self.db.commit()
        self.db.refresh(member)

        # Create member folder for sample photos
        member_folder = os.path.join(self.base_faces_dir, str(member.id))
        os.makedirs(member_folder, exist_ok=True)

        return member

    def get_member_by_id(self, member_id: int) -> Optional[Member]:
        """Retrieve member by primary key."""
        return self.db.query(Member).filter(Member.id == member_id).first()

    def list_members(
        self,
        active_only: bool = True,
        role: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> List[Member]:
        """List family members with optional filters."""
        query = self.db.query(Member)
        if active_only:
            query = query.filter(Member.is_active == True)
        if role:
            query = query.filter(Member.role.ilike(f"%{role}%"))
        if search_query:
            term = f"%{search_query}%"
            query = query.filter(
                or_(Member.full_name.ilike(term), Member.role.ilike(term))
            )
        return query.order_by(Member.id).all()

    def update_member(
        self,
        member_id: int,
        **kwargs: Any,
    ) -> Optional[Member]:
        """Update information of an existing member."""
        member = self.get_member_by_id(member_id)
        if not member:
            return None

        allowed_fields = {
            "full_name",
            "role",
            "age",
            "date_of_birth",
            "gender",
            "phone_number",
            "safety_notes",
            "is_active",
        }
        for field, value in kwargs.items():
            if field in allowed_fields and hasattr(member, field):
                setattr(member, field, value)

        member.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(member)
        return member

    def delete_member(self, member_id: int) -> bool:
        """Delete member and all associated faces, photos and logs."""
        member = self.get_member_by_id(member_id)
        if not member:
            return False

        # Remove photos directory
        member_folder = os.path.join(self.base_faces_dir, str(member_id))
        if os.path.exists(member_folder):
            shutil.rmtree(member_folder, ignore_errors=True)

        self.db.delete(member)
        self.db.commit()
        return True

    # =========================================================================
    # 2. FACE PHOTOS & EMBEDDING MANAGEMENT
    # =========================================================================

    def add_member_face(
        self,
        member_id: int,
        image_path: str,
        embedding: np.ndarray,
        model_name: str = "insightface-arcface",
        quality_score: Optional[float] = None,
        is_primary: bool = False,
        copy_image_to_member_folder: bool = True,
    ) -> Optional[MemberFace]:
        """Register a sample face image and its feature embedding vector for a member.
        
        Args:
            member_id: Member primary key.
            image_path: Original path to face image file.
            embedding: 1D numpy array representing the face vector.
            model_name: Name of face recognition model used.
            quality_score: Confidence/quality score.
            is_primary: Whether this is the primary avatar face.
            copy_image_to_member_folder: If True, copy image to data/members/{id}/.
        """
        member = self.get_member_by_id(member_id)
        if not member:
            return None

        final_image_path = image_path
        if copy_image_to_member_folder and os.path.exists(image_path):
            member_folder = os.path.join(self.base_faces_dir, str(member_id))
            os.makedirs(member_folder, exist_ok=True)
            filename = f"face_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}{os.path.splitext(image_path)[1]}"
            dest_path = os.path.join(member_folder, filename)
            shutil.copy2(image_path, dest_path)
            final_image_path = dest_path

        # If primary, reset other faces
        if is_primary:
            self.db.query(MemberFace).filter(
                MemberFace.member_id == member_id
            ).update({"is_primary": False})

        face = MemberFace(
            member_id=member_id,
            image_path=final_image_path,
            quality_score=quality_score,
            is_primary=is_primary,
        )
        face.set_embedding_array(embedding, model_name=model_name)

        self.db.add(face)
        self.db.commit()
        self.db.refresh(face)
        return face

    def remove_face(self, face_id: int) -> bool:
        """Remove a face photo and its embedding from database."""
        face = self.db.query(MemberFace).filter(MemberFace.id == face_id).first()
        if not face:
            return False

        if os.path.exists(face.image_path):
            try:
                os.remove(face.image_path)
            except OSError:
                pass

        self.db.delete(face)
        self.db.commit()
        return True

    def get_member_faces(self, member_id: int) -> List[MemberFace]:
        """Get all registered face records for a member."""
        return (
            self.db.query(MemberFace)
            .filter(MemberFace.member_id == member_id)
            .order_by(MemberFace.id)
            .all()
        )

    # =========================================================================
    # 3. FACE VECTOR SEARCH & MATCHING ENGINE
    # =========================================================================

    def get_all_active_face_embeddings(self) -> List[Dict[str, Any]]:
        """Retrieve all registered face embeddings in the database.
        
        Useful for pre-loading into memory or vector index for fast real-time matching.
        """
        results = (
            self.db.query(MemberFace, Member)
            .join(Member, MemberFace.member_id == Member.id)
            .filter(Member.is_active == True)
            .all()
        )

        cache = []
        for face, member in results:
            emb = face.get_embedding_array()
            if emb.size > 0:
                cache.append(
                    {
                        "face_id": face.id,
                        "member_id": member.id,
                        "full_name": member.full_name,
                        "role": member.role,
                        "embedding": emb,
                        "model_name": face.model_name,
                    }
                )
        return cache

    def match_face_embedding(
        self,
        query_embedding: np.ndarray,
        threshold: float = 0.5,
        metric: str = "cosine",
    ) -> Tuple[Optional[Member], float, Optional[int]]:
        """Match a detected face embedding vector against the database.
        
        Args:
            query_embedding: Extracted feature vector from live video frame.
            threshold: Minimum cosine similarity score (e.g., 0.5 - 0.6) to accept identity.
            metric: 'cosine' or 'euclidean'.
            
        Returns:
            Tuple of (Member or None, similarity_score, matched_face_id).
            If no match exceeds threshold, Member is None ("Stranger").
        """
        all_embeddings = self.get_all_active_face_embeddings()
        if not all_embeddings:
            return None, 0.0, None

        q_vec = np.asarray(query_embedding, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return None, 0.0, None

        best_score = -1.0 if metric == "cosine" else float("inf")
        best_member_id = None
        best_face_id = None

        for item in all_embeddings:
            db_vec = item["embedding"]
            if db_vec.shape != q_vec.shape:
                continue

            if metric == "cosine":
                db_norm = np.linalg.norm(db_vec)
                if db_norm == 0:
                    continue
                score = float(np.dot(q_vec, db_vec) / (q_norm * db_norm))
                if score > best_score:
                    best_score = score
                    best_member_id = item["member_id"]
                    best_face_id = item["face_id"]
            else:  # euclidean
                dist = float(np.linalg.norm(q_vec - db_vec))
                if dist < best_score:
                    best_score = dist
                    best_member_id = item["member_id"]
                    best_face_id = item["face_id"]

        if metric == "cosine":
            if best_score >= threshold and best_member_id is not None:
                member = self.get_member_by_id(best_member_id)
                return member, best_score, best_face_id
            return None, max(0.0, best_score), None
        else:
            # For euclidean distance, lower is better. Assume threshold is max distance.
            if best_score <= threshold and best_member_id is not None:
                member = self.get_member_by_id(best_member_id)
                return member, best_score, best_face_id
            return None, best_score, None

    # =========================================================================
    # 4. ACTIVITY LOGGING & RETRIEVAL
    # =========================================================================

    def log_activity(
        self,
        track_id: int,
        member_id: Optional[int] = None,
        person_name: str = "Stranger",
        is_stranger: bool = False,
        confidence: float = 0.0,
        camera_id: str = "cam_default",
        location: Optional[str] = None,
        snapshot_path: Optional[str] = None,
        session_id: Optional[str] = None,
        duration_seconds: float = 0.0,
    ) -> ActivityLog:
        """Record an appearance event of a member or stranger."""
        log = ActivityLog(
            session_id=session_id,
            track_id=track_id,
            member_id=member_id,
            person_name=person_name,
            is_stranger=is_stranger,
            confidence=confidence,
            camera_id=camera_id,
            location=location,
            first_seen=datetime.now(timezone.utc),
            last_seen=datetime.now(timezone.utc),
            duration_seconds=duration_seconds,
            snapshot_path=snapshot_path,
        )
        self.db.add(log)
        self.db.commit()
        self.db.refresh(log)
        return log

    def get_member_activity_history(
        self,
        member_id: int,
        limit: int = 50,
    ) -> List[ActivityLog]:
        """Get appearance history for a specific family member."""
        return (
            self.db.query(ActivityLog)
            .filter(ActivityLog.member_id == member_id)
            .order_by(desc(ActivityLog.first_seen))
            .limit(limit)
            .all()
        )

    # =========================================================================
    # 5. SECURITY ALERTS & ANOMALIES
    # =========================================================================

    def create_security_alert(
        self,
        alert_type: str,
        description: str,
        severity: str = "MEDIUM",
        member_id: Optional[int] = None,
        track_id: Optional[int] = None,
        camera_id: str = "cam_default",
        location: Optional[str] = None,
        evidence_image_path: Optional[str] = None,
        evidence_video_path: Optional[str] = None,
    ) -> SecurityAlert:
        """Create a new abnormal behavior or security intrusion alert."""
        alert = SecurityAlert(
            alert_type=alert_type,
            severity=severity,
            member_id=member_id,
            track_id=track_id,
            camera_id=camera_id,
            location=location,
            description=description,
            evidence_image_path=evidence_image_path,
            evidence_video_path=evidence_video_path,
            is_resolved=False,
            created_at=datetime.now(timezone.utc),
        )
        self.db.add(alert)
        self.db.commit()
        self.db.refresh(alert)
        return alert

    def get_member_alerts(
        self,
        member_id: int,
        limit: int = 50,
    ) -> List[SecurityAlert]:
        """Get safety alerts related to a specific member (e.g. child near balcony, elder fall)."""
        return (
            self.db.query(SecurityAlert)
            .filter(SecurityAlert.member_id == member_id)
            .order_by(desc(SecurityAlert.created_at))
            .limit(limit)
            .all()
        )

    def list_alerts(
        self,
        alert_type: Optional[str] = None,
        unresolved_only: bool = False,
        limit: int = 100,
    ) -> List[SecurityAlert]:
        """List alerts with optional filters."""
        query = self.db.query(SecurityAlert)
        if alert_type:
            query = query.filter(SecurityAlert.alert_type == alert_type)
        if unresolved_only:
            query = query.filter(SecurityAlert.is_resolved == False)
        return query.order_by(desc(SecurityAlert.created_at)).limit(limit).all()
