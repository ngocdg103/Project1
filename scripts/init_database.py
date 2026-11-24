"""Database initialization script for CCTV Family Security System.

Creates database tables and populates sample family members and test embeddings.
"""

import os
import sys
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.database.connection import init_db, DatabaseSession, DEFAULT_DB_PATH
from src.database.member_service import MemberService


def seed_sample_data():
    """Populate initial family members and safety profiles."""
    print("Initializing database tables...")
    init_db(drop_all=True)
    print(f"Database created at: {DEFAULT_DB_PATH}")

    with DatabaseSession() as db:
        service = MemberService(db)

        # 1. Create Sample Family Members
        print("\n--- Seeding Family Members ---")
        dad = service.create_member(
            full_name="Nguyễn Văn An",
            role="Bố (Chủ hộ)",
            age=42,
            date_of_birth="1984-05-15",
            gender="Nam",
            phone_number="0912345678",
            safety_notes="Quản trị viên hệ thống camera",
        )
        print(f"Created member: {dad.full_name} (ID: {dad.id}, Role: {dad.role})")

        mom = service.create_member(
            full_name="Trần Thị Bình",
            role="Mẹ",
            age=40,
            date_of_birth="1986-09-20",
            gender="Nữ",
            phone_number="0987654321",
            safety_notes="Nhận thông báo an ninh chính",
        )
        print(f"Created member: {mom.full_name} (ID: {mom.id}, Role: {mom.role})")

        child = service.create_member(
            full_name="Nguyễn Minh Khang",
            role="Con trai",
            age=6,
            date_of_birth="2020-03-10",
            gender="Nam",
            safety_notes="Trẻ nhỏ: Cảnh báo ngay khi đến gần khu vực nguy hiểm (ban công tầng 2, cầu thang, hồ bơi)",
        )
        print(f"Created member: {child.full_name} (ID: {child.id}, Role: {child.role})")

        grandpa = service.create_member(
            full_name="Nguyễn Văn Hùng",
            role="Ông nội",
            age=72,
            date_of_birth="1954-11-02",
            gender="Nam",
            phone_number="0903112233",
            safety_notes="Người cao tuổi: Cần giám sát nguy cơ té ngã / đột quỵ, hạn chế đi lại lúc đêm muộn",
        )
        print(f"Created member: {grandpa.full_name} (ID: {grandpa.id}, Role: {grandpa.role})")

        # 2. Add sample registered face embeddings (512-dim ArcFace normalized vectors)
        print("\n--- Registering Sample Face Embeddings ---")
        np.random.seed(42)

        # Generate unique base vectors for each member
        dad_vec = np.random.randn(512).astype(np.float32)
        dad_vec /= np.linalg.norm(dad_vec)

        mom_vec = np.random.randn(512).astype(np.float32)
        mom_vec /= np.linalg.norm(mom_vec)

        child_vec = np.random.randn(512).astype(np.float32)
        child_vec /= np.linalg.norm(child_vec)

        # Register faces
        f1 = service.add_member_face(
            member_id=dad.id,
            image_path="data/members/1/dad_front.jpg",
            embedding=dad_vec,
            model_name="insightface-arcface",
            quality_score=0.98,
            is_primary=True,
            copy_image_to_member_folder=False,
        )
        print(f"Registered face for {dad.full_name}: ID {f1.id}, Dim: {f1.embedding_dim}")

        f2 = service.add_member_face(
            member_id=mom.id,
            image_path="data/members/2/mom_front.jpg",
            embedding=mom_vec,
            model_name="insightface-arcface",
            quality_score=0.97,
            is_primary=True,
            copy_image_to_member_folder=False,
        )
        print(f"Registered face for {mom.full_name}: ID {f2.id}, Dim: {f2.embedding_dim}")

        f3 = service.add_member_face(
            member_id=child.id,
            image_path="data/members/3/child_front.jpg",
            embedding=child_vec,
            model_name="insightface-arcface",
            quality_score=0.95,
            is_primary=True,
            copy_image_to_member_folder=False,
        )
        print(f"Registered face for {child.full_name}: ID {f3.id}, Dim: {f3.embedding_dim}")

        # 3. Test Face Recognition Matching
        print("\n--- Testing Face Vector Matching ---")
        # Query with dad vector + slight noise (simulate real CCTV detection)
        noisy_dad_vec = dad_vec + 0.05 * np.random.randn(512).astype(np.float32)
        noisy_dad_vec /= np.linalg.norm(noisy_dad_vec)

        matched_member, sim_score, face_id = service.match_face_embedding(
            noisy_dad_vec, threshold=0.6, metric="cosine"
        )
        print(f"Query 1 (Known Dad): Matched={matched_member.full_name if matched_member else 'Stranger'}, Cosine Similarity={sim_score:.4f}")

        # Query with random stranger vector
        stranger_vec = np.random.randn(512).astype(np.float32)
        stranger_vec /= np.linalg.norm(stranger_vec)

        stranger_match, s_score, _ = service.match_face_embedding(
            stranger_vec, threshold=0.6, metric="cosine"
        )
        print(f"Query 2 (Stranger): Matched={stranger_match.full_name if stranger_match else 'Stranger / Unknown'}, Cosine Similarity={s_score:.4f}")

        # 4. Insert Sample Activity and Security Alerts
        print("\n--- Logging Activity & Security Alerts ---")
        service.log_activity(
            track_id=1,
            member_id=dad.id,
            person_name=dad.full_name,
            is_stranger=False,
            confidence=float(sim_score),
            camera_id="cam_living_room",
            location="Phòng khách",
            duration_seconds=120.0,
        )

        service.log_activity(
            track_id=2,
            member_id=None,
            person_name="Người lạ (Stranger)",
            is_stranger=True,
            confidence=0.88,
            camera_id="cam_front_gate",
            location="Cổng chính",
            duration_seconds=45.0,
        )

        service.create_security_alert(
            alert_type="loitering",
            severity="MEDIUM",
            track_id=2,
            camera_id="cam_front_gate",
            location="Cổng chính",
            description="Phát hiện người lạ lảng vảng trước cổng chính quá 30 giây.",
        )

        service.create_security_alert(
            alert_type="zone_intrusion",
            severity="HIGH",
            member_id=child.id,
            track_id=3,
            camera_id="cam_balcony",
            location="Ban công tầng 2",
            description="CẢNH BÁO AN TOÀN: Bé Nguyễn Minh Khang đang tiếp cận khu vực ban công nguy hiểm!",
        )

        print("Database successfully initialized with sample data.")


if __name__ == "__main__":
    seed_sample_data()
