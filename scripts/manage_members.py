"""CLI Tool to manage family members in the CCTV system.

Usage:
    python scripts/manage_members.py list
    python scripts/manage_members.py search "Bố"
    python scripts/manage_members.py add --name "Nguyễn Văn C" --role "Chú" --age 35
    python scripts/manage_members.py history --id 1
    python scripts/manage_members.py delete --id 4
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.database.connection import DatabaseSession
from src.database.member_service import MemberService


def cmd_list(service: MemberService, args):
    members = service.list_members(active_only=not args.all)
    if not members:
        print("Chưa có thành viên nào trong cơ sở dữ liệu.")
        return

    print(f"\n{'='*75}")
    print(f"{'ID':<4} | {'Họ và tên':<22} | {'Vai trò/Quan hệ':<18} | {'Tuổi':<5} | {'Số ảnh mẫu'}")
    print(f"{'-'*75}")
    for m in members:
        face_count = len(m.faces)
        print(f"{m.id:<4} | {m.full_name:<22} | {m.role:<18} | {str(m.age or '-'):<5} | {face_count}")
    print(f"{'='*75}\n")


def cmd_search(service: MemberService, args):
    members = service.list_members(search_query=args.query)
    if not members:
        print(f"Không tìm thấy thành viên nào khớp với từ khóa '{args.query}'.")
        return

    print(f"\nKết quả tìm kiếm cho: '{args.query}' ({len(members)} kết quả):")
    for m in members:
        print(f"- [ID: {m.id}] {m.full_name} ({m.role}) | Tuổi: {m.age or 'N/A'} | Ghi chú: {m.safety_notes or 'Không'}")


def cmd_add(service: MemberService, args):
    member = service.create_member(
        full_name=args.name,
        role=args.role,
        age=args.age,
        gender=args.gender,
        phone_number=args.phone,
        safety_notes=args.notes,
    )
    print(f"\nĐã thêm thành viên thành công!")
    print(f"ID: {member.id}")
    print(f"Họ tên: {member.full_name}")
    print(f"Vai trò: {member.role}")
    print(f"Thư mục lưu ảnh mẫu: data/members/{member.id}/\n")


def cmd_history(service: MemberService, args):
    member = service.get_member_by_id(args.id)
    if not member:
        print(f"Không tìm thấy thành viên với ID {args.id}.")
        return

    print(f"\n--- LỊCH SỬ XUẤT HIỆN CỦA: {member.full_name} ({member.role}) ---")
    logs = service.get_member_activity_history(args.id)
    if not logs:
        print("Chưa có lịch sử xuất hiện nào.")
    else:
        for log in logs:
            time_str = log.first_seen.strftime("%Y-%m-%d %H:%M:%S")
            print(f"- [{time_str}] Vị trí: {log.location or 'Không rõ'} | Camera: {log.camera_id} | Thời lượng: {log.duration_seconds:.1f}s")

    print(f"\n--- CẢNH BÁO AN NINH LIÊN QUAN ---")
    alerts = service.get_member_alerts(args.id)
    if not alerts:
        print("Không có cảnh báo an ninh nào.")
    else:
        for al in alerts:
            al_time = al.created_at.strftime("%Y-%m-%d %H:%M:%S")
            print(f"- [{al_time}] [{al.severity}] {al.alert_type.upper()}: {al.description}")
    print()


def cmd_delete(service: MemberService, args):
    success = service.delete_member(args.id)
    if success:
        print(f"Đã xóa thành viên ID {args.id} và toàn bộ dữ liệu ảnh liên quan.")
    else:
        print(f"Không tìm thấy thành viên với ID {args.id}.")


def main():
    parser = argparse.ArgumentParser(description="Quản lý thành viên gia đình trong hệ thống CCTV")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = subparsers.add_parser("list", help="Liệt kê danh sách thành viên")
    p_list.add_argument("--all", action="store_true", help="Bao gồm cả thành viên bị vô hiệu hóa")

    # search
    p_search = subparsers.add_parser("search", help="Tìm kiếm thành viên theo tên hoặc vai trò")
    p_search.add_argument("query", type=str, help="Từ khóa tìm kiếm")

    # add
    p_add = subparsers.add_parser("add", help="Thêm thành viên gia đình mới")
    p_add.add_argument("--name", required=True, type=str, help="Họ và tên")
    p_add.add_argument("--role", required=True, type=str, help="Vai trò/quan hệ (Bố, Mẹ, Con, Ông, Bà...)")
    p_add.add_argument("--age", type=int, default=None, help="Tuổi")
    p_add.add_argument("--gender", type=str, default=None, help="Giới tính (Nam/Nữ)")
    p_add.add_argument("--phone", type=str, default=None, help="Số điện thoại")
    p_add.add_argument("--notes", type=str, default=None, help="Ghi chú an toàn / lưu ý đặc biệt")

    # history
    p_hist = subparsers.add_parser("history", help="Xem lịch sử xuất hiện và cảnh báo của thành viên")
    p_hist.add_argument("--id", required=True, type=int, help="ID của thành viên")

    # delete
    p_del = subparsers.add_parser("delete", help="Xóa thành viên")
    p_del.add_argument("--id", required=True, type=int, help="ID của thành viên")

    args = parser.parse_args()

    with DatabaseSession() as db:
        service = MemberService(db)
        if args.command == "list":
            cmd_list(service, args)
        elif args.command == "search":
            cmd_search(service, args)
        elif args.command == "add":
            cmd_add(service, args)
        elif args.command == "history":
            cmd_history(service, args)
        elif args.command == "delete":
            cmd_delete(service, args)


if __name__ == "__main__":
    main()
