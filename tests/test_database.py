"""Unit tests for CCTV system database and member service."""

import os
import sys
import unittest
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.database.models import Base, Member, MemberFace, ActivityLog, SecurityAlert
from src.database.member_service import MemberService


class TestDatabaseAndMemberService(unittest.TestCase):
    """Test suite for SQLite in-memory database and MemberService operations."""

    def setUp(self):
        # Create an in-memory SQLite database for isolated testing
        self.engine = create_engine("sqlite:///:memory:", echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.db = self.Session()
        self.test_faces_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "tmp_faces"))
        self.service = MemberService(self.db, base_faces_dir=self.test_faces_dir)

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(self.engine)
        if os.path.exists(self.test_faces_dir):
            import shutil
            shutil.rmtree(self.test_faces_dir, ignore_errors=True)

    def test_create_and_list_members(self):
        member = self.service.create_member(
            full_name="Nguyễn Văn A",
            role="Bố",
            age=38,
            safety_notes="Không có",
        )
        self.assertIsNotNone(member.id)
        self.assertEqual(member.full_name, "Nguyễn Văn A")

        members = self.service.list_members()
        self.assertEqual(len(members), 1)
        self.assertEqual(members[0].role, "Bố")

    def test_search_member(self):
        self.service.create_member(full_name="Trần Thị B", role="Mẹ", age=36)
        self.service.create_member(full_name="Trần Văn C", role="Con trai", age=10)

        results = self.service.list_members(search_query="Trần")
        self.assertEqual(len(results), 2)

        results_role = self.service.list_members(search_query="Con")
        self.assertEqual(len(results_role), 1)
        self.assertEqual(results_role[0].full_name, "Trần Văn C")

    def test_update_and_delete_member(self):
        member = self.service.create_member(full_name="Lê Văn D", role="Khách", age=25)
        m_id = member.id

        updated = self.service.update_member(m_id, role="Người giúp việc", age=26)
        self.assertEqual(updated.role, "Người giúp việc")
        self.assertEqual(updated.age, 26)

        deleted = self.service.delete_member(m_id)
        self.assertTrue(deleted)
        self.assertIsNone(self.service.get_member_by_id(m_id))

    def test_face_embedding_storage_and_matching(self):
        member = self.service.create_member(full_name="Nguyễn Thị E", role="Con gái", age=7)

        # Generate synthetic 512-dim normalized vector
        vec = np.random.randn(512).astype(np.float32)
        vec /= np.linalg.norm(vec)

        face = self.service.add_member_face(
            member_id=member.id,
            image_path="dummy_path.jpg",
            embedding=vec,
            model_name="insightface-arcface",
            quality_score=0.99,
            is_primary=True,
            copy_image_to_member_folder=False,
        )
        self.assertIsNotNone(face.id)

        # Check deserialization
        restored_vec = face.get_embedding_array()
        np.testing.assert_allclose(vec, restored_vec, rtol=1e-5, atol=1e-6)

        # Test exact match
        matched, sim, face_id = self.service.match_face_embedding(vec, threshold=0.6)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.id, member.id)
        self.assertAlmostEqual(sim, 1.0, places=4)

        # Test stranger (orthogonal/random vector)
        stranger_vec = np.random.randn(512).astype(np.float32)
        stranger_vec /= np.linalg.norm(stranger_vec)
        matched_stranger, sim_stranger, _ = self.service.match_face_embedding(stranger_vec, threshold=0.7)
        self.assertIsNone(matched_stranger)

    def test_activity_log_and_alerts(self):
        member = self.service.create_member(full_name="Phạm Văn F", role="Ông", age=75)

        log = self.service.log_activity(
            track_id=10,
            member_id=member.id,
            person_name=member.full_name,
            is_stranger=False,
            confidence=0.95,
            location="Sân vườn",
        )
        self.assertIsNotNone(log.id)

        alert = self.service.create_security_alert(
            alert_type="fall_detected",
            severity="CRITICAL",
            member_id=member.id,
            location="Sân vườn",
            description="Phát hiện đối tượng té ngã ở sân vườn!",
        )
        self.assertIsNotNone(alert.id)

        member_alerts = self.service.get_member_alerts(member.id)
        self.assertEqual(len(member_alerts), 1)
        self.assertEqual(member_alerts[0].alert_type, "fall_detected")


if __name__ == "__main__":
    unittest.main()
